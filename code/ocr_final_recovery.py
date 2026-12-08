#!/usr/bin/env python3
"""Final targeted recovery: audit, plan, explicitly execute, reconcile.

Uses frozen matching and geometry, with no manual data, imputation or changes
 to primary caches. Suspect row shifts are evidence flags, not corrections.
Reuses the original core-only secondary OCR parser and admission rules.
Run from the repository root; no calls unless --execute is provided.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2

from ocr_common import CORE, core, regime, read_csv, write_csv
from ocr_ordered_matching import key, items, panel_key, source_panel
from ocr_targeted_masks import BASE, EXP, digest, read_records, prepare_panel
from ocr_targeted_execute import run as execute_masks, plan as preflight_masks
from ocr_secondary_reconciliation import run as reconcile, parse_cache

LEGACY_POS = re.compile(r'-tbl-(\d+)\.html-r(\d+)$')


def label(pk):
    y, page, side, col = pk
    return f'{y}_p{page:04d}_{side}_{col}'


def pkset(row):
    return {p for rid in items(row, 'source_row_ids') if (p := source_panel(rid))}


def integer(v):
    return int(v or 0)


def yes(v):
    return str(v).strip().lower() in {'true', '1'}


def indexed(rows, fn, what):
    out = {}
    for r in rows:
        k = fn(r)
        if k in out:
            raise ValueError(f'Duplicate {what}: {k}')
        out[k] = r
    return out


def original_position(row):
    found = []
    for rid in items(row, 'source_row_ids'):
        m = LEGACY_POS.search(rid)
        p = source_panel(rid)
        if m and p:
            found.append((p, int(m[1]), int(m[2])))
    if not found or len({(p,t) for p,t,_ in found}) != 1:
        return None
    p,t,_ = found[0]
    return p,t,min(n for _,_,n in found),max(n for _,_,n in found)


def shift_chains(conflicts, roster):
    # Detect chains of adjacent source spans whose suggested IDs point to the
    # preceding/following printed association. Require same historical canton.
    # This is not a new identity matching rule and does not change any record.
    grouped = defaultdict(list)
    for r in conflicts:
        pos = original_position(r)
        a,b = key(r,'original_cassini_id'),key(r,'proposed_cassini_id')
        if not pos or a == b or a not in roster or b not in roster:
            continue
        ca,cb = roster[a]['deppct'],roster[b]['deppct']
        if not ca or ca != cb:
            continue
        p,t,lo,hi = pos
        grouped[p,t,ca].append((lo,hi,a,b))
    chains = []
    for (p,t,ca), rr in sorted(grouped.items()):
        rr.sort()
        chain = []
        direction = None
        def flush():
            if len(chain) >= 2:
                chains.append(dict(panel_id=label(p),year=p[0],pdf_page=p[1],side=p[2],panel=p[3],
                    table=t,canton_id=ca,first_html_row=chain[0][0],last_html_row=chain[-1][1],
                    linked_conflicts=len(chain),direction=direction,
                    original_ids=json.dumps([a[1] for _,_,a,b in chain]),
                    proposed_ids=json.dumps([b[1] for _,_,a,b in chain]),
                    status='suspected_row_shift_not_verified'))
        for row in rr:
            if not chain:
                chain = [row]; direction = None; continue
            prev = chain[-1]
            d = ('values_point_to_previous_id' if row[3] == prev[2] else
                 'values_point_to_next_id' if prev[3] == row[2] else None)
            if row[0] == prev[1]+1 and d and direction in (None,d):
                chain.append(row); direction = d
            else:
                flush(); chain=[row]; direction=None
        flush()
    return chains


def input_paths(exp):
    return dict(panel=exp/'secondary_reconciliation/provisional_panel_v3.csv',
        mapping=exp/'historical_mapping/commune_year_reference.csv',
        conflicts=exp/'longitudinal_matching_recovered_pages/existing_identity_conflicts.csv',
        primary_candidate_audit=exp/'longitudinal_matching_recovered_pages/candidate_identity_audit.csv',
        quarantine=exp/'ordered_matching_recovered_pages/quarantined_panels.csv',
        queue=exp/'targeted_review/panel_review_queue.csv',
        secondary_audit=exp/'secondary_reconciliation/secondary_row_audit.csv',
        base_panel=exp/'repeated_name_matching/provisional_panel_v3.csv')


def audit(root, *, exp=None, cache_dir=None):
    exp = Path(exp) if exp is not None else root / EXP
    cache_dir = Path(cache_dir) if cache_dir is not None else exp / "masked_cache"
    paths = input_paths(exp)
    panel = indexed(read_csv(paths['panel']),key,'latest panel key')
    roster = indexed(read_csv(paths['mapping']),key,'historical roster key')
    queue = indexed(read_csv(paths['queue']),panel_key,'review panel')
    if len({r['dep'] for r in roster.values()}) != 1:
        raise ValueError('One department per experiment is required')
    if {y for y,_ in panel} != {y for y,_ in roster}:
        raise ValueError('Panel and roster cover different years')
    conflicts = read_csv(paths['conflicts'])
    secondary = read_csv(paths['secondary_audit'])
    quarantine = {panel_key(r) for r in read_csv(paths['quarantine'])}
    conflict_keys = set()
    bad_panels = set(quarantine)
    flags = defaultdict(set)
    details = []
    conflict_by_panel = defaultdict(set)
    def flag(k, typ, pk=None, evidence=''):
        if k not in panel:
            return
        flags[k].add(typ)
        ps = {pk} if pk else pkset(panel[k])
        for p in sorted(ps):
            details.append(dict(year=k[0],cassini_id=k[1],panel_id=label(p),flag=typ,evidence=evidence))
        if not ps:
            details.append(dict(year=k[0],cassini_id=k[1],panel_id='',flag=typ,evidence=evidence))
    for r in conflicts:
        a,b=key(r,'original_cassini_id'),key(r,'proposed_cassini_id')
        conflict_keys.update((a,b))
        for p in pkset(r):
            conflict_by_panel[p].add(a); bad_panels.add(p)
            flag(a,'longitudinal_identity_conflict',p,f'proposed alternative {b[1]}')
        flag(b,'potential_identity_conflict_target',evidence=f'competing original ID {a[1]}')
    for r in secondary:
        if r.get('secondary_status') == 'existing_value_conflict' and r.get('mapped_cassini_id'):
            k=key(r,'mapped_cassini_id'); p=panel_key(r)
            conflict_keys.add(k); bad_panels.add(p)
            flag(k,'cross_pass_value_conflict',p,r['source_row_id'])
    for k,r in panel.items():
        if k not in roster: flag(k,'outside_historical_roster')
        if None in core(r): flag(k,'incomplete_core')
    # Use only original BNF reference rows, never imputed or recovered values,
    # and exclude previously conflicted IDs and panels. No financial variable
    # is expected to be constant over years. The existing census regimes are
    # inherited from the frozen longitudinal stage, not fitted here.
    refs=defaultdict(dict)
    for k,r in panel.items():
        vals=core(r)
        if (k in roster and k not in conflict_keys and r.get('v3_origin')=='original_provisional'
            and pkset(r) and not pkset(r)&bad_panels and None not in vals[:2]):
            refs[k[1]][k[0]]=vals[:2]
    for k,r in panel.items():
        if k not in roster or k in conflict_keys: continue
        y,cid=k; fp=core(r)[:2]
        if None in fp: continue
        other={yy:v for yy,v in refs[cid].items() if yy!=y}
        same={yy:v for yy,v in other.items() if regime(yy)==regime(y)}
        # Unanimity across at least two other years, not majority votes.
        if len(same)>=2 and len(set(same.values()))==1 and fp!=next(iter(same.values())):
            flag(k,'same_census_fingerprint_disagreement',evidence=json.dumps(same,sort_keys=True))
        elif len(other)>=2 and len({v[1] for v in other.values()})==1 and fp[1]!=next(iter(other.values()))[1]:
            flag(k,'area_disagreement',evidence=json.dumps(other,sort_keys=True))
    chains=shift_chains(conflicts,roster)
    chain_by_panel=defaultdict(int)
    for r in chains:
        chain_by_panel[panel_key(r)] = max(chain_by_panel[panel_key(r)],r['linked_conflicts'])
    by_panel=defaultdict(lambda:defaultdict(set))
    for r in details:
        if r['panel_id']:
            by_panel[r['panel_id']][r['flag']].add(key(r))
    cache_counts={}
    for p in sorted(cache_dir.glob('*.json')):
        data=json.loads(p.read_text(encoding='utf-8'))
        if data.get('mask_scope')=='core_only':
            pk,rows=parse_cache(p)
            cache_counts[p.stem]=sum(r['parse_status']=='candidate' for r in rows)
        else:
            # Exploratory masked caches are still a previous OCR attempt.
            cache_counts[p.stem]=None
    rows=[]
    for pk,q in queue.items():
        pid=label(pk)
        if q['panel_id'] != pid: raise ValueError(f'Inconsistent queue panel ID: {pid}')
        f=by_panel[pid]
        ic=len(conflict_by_panel[pk]); secondary_con=len(f['cross_pass_value_conflict'])
        numerical=set().union(f['same_census_fingerprint_disagreement'],f['area_disagreement'],f['incomplete_core'])
        gap=integer(q['positive_geometry_count_gap'])
        cached=pid in cache_counts
        best=cache_counts.get(pid)
        if best is not None and yes(q['geometry_fully_supported']):
            gap=max(0,integer(q['geometry_row_proposals'])-max(best,integer(q['combined_baseline_recovered_rows'])))
        # Coverage hints and unassigned rows do not alone justify a new call.
        signal=max(ic,secondary_con,len(numerical),gap,len(f['outside_historical_roster']))
        if cached: status='previous_mask_cache_no_new_submission'
        elif not signal: status='no_direct_error_signal'
        elif not yes(q['geometry_fully_supported']): status='blocked_unreliable_geometry'
        else: status='eligible_for_mask_review'
        rows.append(dict(panel_id=pid,year=pk[0],pdf_page=pk[1],side=pk[2],panel=pk[3],
            status=status,linked_shift_conflicts=chain_by_panel[pk],identity_conflicts=ic,
            secondary_value_conflicts=secondary_con,numerical_flags=len(numerical),
            unexpected_keys=len(f['outside_historical_roster']),geometry_count_gap=gap,
            unassigned_candidates=integer(q['unassigned_candidate_groups']),
            prior_mask_cached=cached,prior_core_only_rows=best,priority_signal=signal,
            source_images=q['source_images']))
    rows.sort(key=lambda r:(-r['linked_shift_conflicts'],-r['priority_signal'],
        -r['identity_conflicts'],-r['geometry_count_gap'],-r['unassigned_candidates'],r['panel_id']))
    for i,r in enumerate(rows,1): r['rank']=i
    return rows,details,chains,dict(historically_matched=len(panel.keys()&roster.keys()),
        expected=len(roster),panel_rows=len(panel),missing=len(roster.keys()-panel.keys()),
        flagged_current_keys=len(flags),identity_conflict_keys=len(conflict_keys),
        shift_chains=len(chains),status_counts=dict(Counter(r['status'] for r in rows)))


def prepare(root,batch,limit, *, exp=None, cache_dir=None, geometry_exp=None, strategy='errors'):
    exp=Path(exp) if exp is not None else root/EXP
    cache_dir=Path(cache_dir) if cache_dir is not None else exp/'masked_cache'
    geometry_exp=Path(geometry_exp) if geometry_exp is not None else exp
    if (batch/'mask_manifest.json').exists():
        raise ValueError('Batch already prepared. Use --execute or choose a new --batch.')
    rows,details,chains,summary=audit(root, exp=exp, cache_dir=cache_dir)
    if strategy == 'gaps':
        rows = sorted(rows, key=lambda r: (-r['geometry_count_gap'],r['panel_id']))
        for rank, row in enumerate(rows,1): row['rank']=rank
    elif strategy != 'errors': raise ValueError('Unknown secondary strategy')
    batch.mkdir(parents=True,exist_ok=True)
    write_csv(batch/'panel_error_audit.csv',rows)
    write_csv(batch/'record_flags.csv',details,['year','cassini_id','panel_id','flag','evidence'])
    write_csv(batch/'suspected_row_shifts.csv',chains,['panel_id','year','pdf_page','side','panel','table','canton_id',
        'first_html_row','last_html_row','linked_conflicts','direction','original_ids','proposed_ids','status'])
    records=[]; failures=[]
    for q in rows:
        if q['status']!='eligible_for_mask_review' or len(records)>=limit: continue
        if strategy == 'gaps' and q['geometry_count_gap'] <= 0: continue
        y=q['year']; pid=q['panel_id']; prefix=f'p{q["pdf_page"]:04d}_{q["side"]}_{q["panel"]}'
        try:
            allowed=(root/BASE/'table_panels'/str(y)/'accepted').resolve()
            imgs=sorted(allowed.glob(f'{prefix}_*dpi.png'))
            if len(imgs)!=1: raise ValueError(f'Expected one accepted source image; found {len(imgs)}')
            source=imgs[0].resolve()
            known=json.loads(q['source_images'])
            if source.parent!=allowed or (known and source not in {(root/s).resolve() for s in known}):
                raise ValueError('Accepted image disagrees with source manifest')
            g=read_records(geometry_exp/'column_geometry_v2'/str(y)/'column_geometry.json')[source.stem]
            r=read_records(geometry_exp/'row_geometry_v3'/str(y)/'row_geometry.json')[source.stem]
            record=prepare_panel(source,g,r,pid,batch,.006)
            record['source_image']=str(source.relative_to(root))
            records.append(record)
            print('Prepared',pid,flush=True)
        except (OSError,ValueError,TypeError,KeyError,cv2.error) as error:
            failures.append(dict(panel_id=pid,error=str(error)))
            print('Blocked',pid,str(error),flush=True)
    write_csv(batch/'mask_preparation_failures.csv',failures,['panel_id','error'])
    (batch/'mask_manifest.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n')
    summary.update(prepared_masks=len(records),mask_preparation_failures=len(failures),ocr_requests=0,
        input_hashes={k:digest(p) for k,p in input_paths(exp).items()},
        existing_cache_hashes={p.name:digest(p) for p in sorted(cache_dir.glob('*.json'))}, strategy=strategy)
    (batch/'audit_metadata.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='input_hashes'},indent=2))
    print('No OCR requests. Review all prepared masks/overlays before --execute.',batch)


def finish(root,batch,execute,limit, *, exp=None, cache_dir=None):
    exp=Path(exp) if exp is not None else root/EXP
    cache_dir=Path(cache_dir) if cache_dir is not None else exp/'masked_cache' 
    meta=json.loads((batch/'audit_metadata.json').read_text())
    current_hashes={k:digest(p) for k,p in input_paths(exp).items()}
    if meta['input_hashes']!=current_hashes:
        raise ValueError('Audit inputs changed since preparation. Prepare a new batch.')
    for name, sha in meta['existing_cache_hashes'].items():
        path=cache_dir/name
        if not path.is_file() or digest(path)!=sha:
            raise ValueError(f'Prior OCR cache changed since preparation: {path}')
    records=json.loads((batch/'mask_manifest.json').read_text())
    if not records: raise ValueError('No approved mask candidates in this batch')
    # Preflight all tasks before any paid call; validate cache and image hashes.
    if execute:
        execute_masks(root,True,limit,batch)
    else:
        tasks=preflight_masks(root,batch)
        if not all(t['cached'] for t in tasks):
            raise ValueError('Batch has uncached tasks; use --execute after mask review')
    out=batch/'reconciled'
    args=SimpleNamespace(panel=exp/'repeated_name_matching/provisional_panel_v3.csv',
        mapping=exp/'historical_mapping/commune_year_reference.csv',
        longitudinal=exp/'longitudinal_matching_recovered_pages',
        ordered=exp/'ordered_matching_recovered_pages',queue=exp/'targeted_review/panel_review_queue.csv',
        cache=cache_dir,output=out)
    # Reconcile ALL cached second passes together against the frozen pre-secondary
    # panel. Old secondary additions may be withheld if a new competing row
    # appears. Never overwrite the previous checkpoint; report every delta.
    reconcile(args)
    before=indexed(read_csv(exp/'secondary_reconciliation/provisional_panel_v3.csv'),key,'previous key')
    after=indexed(read_csv(out/'provisional_panel_v3.csv'),key,'new key')
    roster=indexed(read_csv(args.mapping),key,'roster key')
    delta=[]
    for k in sorted(before.keys()|after.keys()):
        status=('new_key' if k not in before else 'withheld_previous_key' if k not in after else
            'changed_core_or_provenance' if before[k]!=after[k] else '')
        if status:
            delta.append(dict(year=k[0],cassini_id=k[1],status=status,
                previous_core=json.dumps(core(before[k])) if k in before else '',
                new_core=json.dumps(core(after[k])) if k in after else '',
                previous_sources=before.get(k,{}).get('source_row_ids',''),
                new_sources=after.get(k,{}).get('source_row_ids','')))
    write_csv(out/'checkpoint_delta.csv',delta,['year','cassini_id','status','previous_core','new_core','previous_sources','new_sources'])
    result=dict(previous_matched=len(before.keys()&roster.keys()),new_matched=len(after.keys()&roster.keys()),
        expected=len(roster),new_keys=len(after.keys()-before.keys()),withheld_keys=len(before.keys()-after.keys()),
        changed_common_keys=sum(before[k]!=after[k] for k in before.keys()&after.keys()))
    (out/'checkpoint_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2)); print('Provisional output:',out)
    print('Conflicts remain flagged; no automatic replacement of existing core values.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--batch',default='batch_01')
    p.add_argument('--max-requests',type=int,default=8)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true')
    g.add_argument('--execute',action='store_true',help='Authorize paid OCR after visual mask review, then reconcile')
    g.add_argument('--reconcile-only',action='store_true',help='Reconcile a fully cached batch without new OCR')
    args=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.batch) or args.max_requests<1:
        p.error('Use a simple batch name and a positive submission cap')
    root=args.root.resolve()
    batch=root/EXP/'final_recovery'/args.batch
    if args.prepare: prepare(root,batch,args.max_requests)
    else: finish(root,batch,args.execute,args.max_requests)


if __name__=='__main__': main()
