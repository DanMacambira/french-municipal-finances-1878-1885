#!/usr/bin/env python3
"""Reconcile targeted core-only secondary OCR, without replacing existing rows.

Uses the annual geography roster only for IDs/names/cantons. Numerical values
are copied from fresh secondary HTML cells, with leave-year-out fingerprints
from non-quarantined original BNF observations. All additions are provisional.
No API requests. Earlier exploratory masks are ignored; the per-response mask
manifest makes this stage reusable across targeted batches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ocr_common import CORE, EXP, core, numeric, regime, read_csv, write_csv
from ocr_ordered_matching import key, items, panel_key, source_panel, canton_words
from ocr_repeated_name_matching import name_words, name_candidates
from ocr_structure_pilot_v2 import grid

CANTON = re.compile(r"^\s*CANTON\s+D(?:E\s+|['’])\s*(.*?)\s*[. ]*$", re.I)
HEADING = re.compile(r'\b(?:TOTAL|TOTAUX|REPORT|REPORTER|CANTON|ARRONDISSEMENT|POPULATION|COMMUNES|NOMS)\b', re.I)


def label(text):
    m = CANTON.fullmatch(text.strip())
    return re.sub(r'\s*\(suite\)\s*$', '', m[1], flags=re.I).strip('. ') if m else None


def parse_cache(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('mask_scope') != 'core_only':
        return None, []
    pk = panel_key(data)
    y, page, side, col = pk
    panel_id = f'{y}_p{page:04d}_{side}_{col}'
    meta = data['mask_manifest_record']
    if (path.stem != panel_id or meta['panel_id'] != panel_id
        or meta['source_sha256'] != data['original_image_sha256']
        or meta['masked_sha256'] != data['image_sha256']
        or data.get('visual_approval') != 'explicit_execute_after_review'):
        raise ValueError(f'Inconsistent secondary cache provenance: {path}')
    if data['response'].get('model') and data['response']['model'] != data['model']:
        raise ValueError(f'Model mismatch: {path}')
    image = str(Path('derived/situation_financiere/table_panels') / str(y) / 'accepted' / Path(meta['source_image']).name)
    out = []
    for pi, pg in enumerate(data['response']['pages']):
        tables = pg.get('tables', [])
        md = pg.get('markdown', '')
        # A heading applies only after its location in the OCR markdown.
        canton, cursor = '', 0
        for ti, table in enumerate(tables):
            marker = f"[{table['id']}]({table['id']})"
            at = md.find(marker, cursor)
            if at >= 0:
                for line in md[cursor:at].splitlines():
                    if (s := label(line)) is not None:
                        canton = s
                cursor = at + len(marker)
            else:
                canton = ''  # Never infer context when table order is unavailable.
            for i, row in enumerate(grid(table['content'])):
                texts = [c.text if c else '' for c in row]
                first = texts[0] if texts else ''
                heading = label(first)
                if heading is not None:
                    canton = heading
                vals = tuple(numeric(v, j, True) for j, v in enumerate(texts[1:6]))
                if heading is not None or HEADING.search(first) or any(c and c.tag == 'th' for c in row):
                    status = 'header_or_heading'
                elif not first and any(texts[1:]):
                    status = 'unnamed_or_subtotal'
                elif not first or len(row) < 6:
                    status = 'not_municipal'
                elif any(c is None or c.origin_row != i or c.origin_col != j or c.rowspan != 1 or c.colspan != 1 or len(c.parts) != 1 for j,c in enumerate(row[:6])):
                    status = 'ambiguous_core_cells'
                elif len(vals) != 5 or None in vals:
                    status = 'incomplete_core'
                elif any(texts[6:]):
                    status = 'unexpected_content_after_mask'
                else:
                    status = 'candidate'
                out.append(dict(year=y,pdf_page=page,side=side,panel=col,panel_id=panel_id,
                    source_row_id=f'{panel_id}:secondary_core:{pi}:{ti}:{i}',source_image=image,
                    source_sha256=data['original_image_sha256'],masked_sha256=data['image_sha256'],
                    cache_file=path.name,cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    raw_name=first,canton_raw=canton,raw_cells=json.dumps(texts,ensure_ascii=False),
                    parse_status=status,**dict(zip(CORE,vals if len(vals)==5 else ('',)*5))))
    return pk, out


def run(args):
    panel = read_csv(args.panel)
    mapping = read_csv(args.mapping)
    audit = read_csv(args.longitudinal/'candidate_identity_audit.csv')
    conflicts = read_csv(args.longitudinal/'existing_identity_conflicts.csv')
    quarantine = read_csv(args.ordered/'quarantined_panels.csv')
    queue = {panel_key(r): r for r in read_csv(args.queue)}
    old = {key(r): r for r in panel}; roster = {key(r): r for r in mapping}
    if len(old) != len(panel) or len(roster) != len(mapping) or len({r['dep'] for r in mapping}) != 1:
        raise ValueError('Non-unique keys or multiple departments')
    if not set(y for y,_ in old) <= set(y for y,_ in roster):
        raise ValueError('Panel years outside mapping')
    if args.output.resolve() in {args.panel.parent.resolve(), args.mapping.parent.resolve(), args.longitudinal.resolve(), args.ordered.resolve(), args.cache.resolve(), args.queue.parent.resolve()}:
        raise ValueError('Use a separate output directory')
    bad_keys = {key(r,c) for r in conflicts for c in ('original_cassini_id','proposed_cassini_id') if r[c]}
    bad_panels = {panel_key(r) for r in quarantine}
    bad_panels.update(s for r in conflicts for rid in items(r,'source_row_ids') if (s:=source_panel(rid)))
    by_canton = defaultdict(list); canton_names = defaultdict(dict)
    for r in mapping:
        y,cid=key(r)
        by_canton[y,r['deppct']].append((r,name_words(r['com_name'])))
        canton_names[y][r['deppct']] = canton_words(r['pct_name'])
    refs=defaultdict(lambda:defaultdict(set)); allowners=defaultdict(set); current=defaultdict(set)
    for r in panel:
        y,cid=key(r); fp=core(r)[:2]
        if None in fp: continue
        current[y,fp].add(cid)
        if (r['v3_origin']=='original_provisional' and (y,cid) in roster and (y,cid) not in bad_keys
            and not any(source_panel(x) in bad_panels for x in items(r,'source_row_ids'))):
            refs[cid][y].add(fp)
            allowners[regime(y),fp].add(cid)
    # Compare against every available primary/legacy/recovered candidate for this panel;
    # this audit is not a substitute for re-reading original primary HTML.
    primary=defaultdict(list)
    for a in audit:
        types=items(a,'source_types')
        if set(types)&{'baseline','legacy','recovered'} and None not in core(a):
            primary[panel_key(a)].append(a)
    rows=[]; panels=set()
    for path in sorted(args.cache.glob('*.json')):
        pk, parsed = parse_cache(path)
        if pk is None: continue
        if pk in panels: raise ValueError(f'Duplicate targeted cache {pk}')
        panels.add(pk); rows.extend(parsed)
    if not panels and not getattr(args, 'allow_empty', False):
        raise ValueError('No targeted core-only secondary caches found')
    candidates=[r for r in rows if r['parse_status']=='candidate']
    for a in candidates:
        y=int(a['year']); pk=panel_key(a); vals=core(a); fp=vals[:2]
        cas={c for c,n in canton_names[y].items() if n==canton_words(a['canton_raw']) and n}
        ca=next(iter(cas)) if len(cas)==1 else ''
        names=name_candidates(a['raw_name'],by_canton[y,ca]) if ca else set()
        supported=[]; weak=[]
        for cid in allowners[regime(y),fp]:
            other={yy:v for yy,v in refs[cid].items() if yy!=y}
            same={yy:v for yy,v in other.items() if regime(yy)==regime(y)}
            ex=sorted(yy for yy,v in same.items() if v=={fp})
            if not ex: continue
            weak.append(cid)
            ar=sorted(yy for yy,v in other.items() if regime(yy)!=regime(y) and {f[1] for f in v}=={fp[1]})
            if ((len(ex)>=2 or (len(ex)>=1 and len(ar)>=2)) and (y,cid) in roster
                and all(len(v)==1 and next(iter(v))[1]==fp[1] for v in other.values())
                and all(v=={fp} for v in same.values())):
                supported.append((cid,ex,ar))
        cid,ex,ar=supported[0] if len(supported)==len(weak)==1 else ('',[],[])
        same_primary=[r for r in primary[pk] if core(r)==vals]
        fp_primary=[r for r in primary[pk] if core(r)[:2]==fp and core(r)!=vals]
        primary_owners={x for r in same_primary+fp_primary for x in items(r,'original_source_owners')}
        occupied=current[y,fp]
        status='proposed'
        if not cid: status='no_unique_strict_reference'
        elif not ca or roster[y,cid]['deppct']!=ca or roster[y,cid]['pct_type']=='6': status='canton_or_pseudo_canton_review'
        elif names and cid not in names: status='name_conflict'
        elif (y,cid) in old:
            status='existing_agrees' if core(old[y,cid])==vals else 'existing_value_conflict'
        elif (y,cid) in bad_keys or occupied-{cid} or primary_owners-{cid}: status='occupied_or_conflicted_identity'
        elif fp_primary: status='primary_numeric_conflict'
        elif pk in bad_panels and names!={cid}: status='quarantined_panel_name_review'
        a.update(mapped_cassini_id=cid,mapped_canton_id=ca,
                 name_candidates=json.dumps(sorted(names)),reference_years=json.dumps(ex),
                 cross_regime_area_years=json.dumps(ar),weak_reference_ids=json.dumps(sorted(weak)),
                 primary_exact_tuple_count=len(same_primary),primary_different_tuple_same_fp_count=len(fp_primary),
                 current_fingerprint_owners=json.dumps(sorted(occupied)),
                 current_values=json.dumps(core(old[y,cid])) if cid and (y,cid) in old else '',
                 quarantined_panel=pk in bad_panels,secondary_status=status)
    # Veto duplicated proposals, including competing unresolved rows with the same fingerprint.
    target_counts=Counter((int(a['year']),a['mapped_cassini_id']) for a in candidates if a['mapped_cassini_id'])
    fp_counts=Counter((int(a['year']),core(a)[:2]) for a in candidates)
    for a in candidates:
        y=int(a['year']); cid=a['mapped_cassini_id']
        if a['secondary_status']=='proposed' and (target_counts[y,cid]!=1 or fp_counts[y,core(a)[:2]]!=1):
            a['secondary_status']='competing_secondary_rows'
    accepted=[a for a in candidates if a['secondary_status']=='proposed']
    new=dict(old)
    for a in accepted:
        y=int(a['year']); cid=a['mapped_cassini_id']; r=roster[y,cid]
        row=dict.fromkeys(panel[0],'')
        row.update(year=str(y),cassini_id=cid,n_candidate_rows='1',source_row_ids=json.dumps([a['source_row_id']]),
                   source_images=json.dumps([a['source_image']]),ocr_names=json.dumps([a['raw_name']],ensure_ascii=False),
                   commune_cleaned=r['com_name_prop'],commune_raw_example=a['raw_name'],all_core_present='True',
                   validation_status='provisional_secondary_ocr_unverified',v3_origin='secondary_ocr_addition',
                   v3_identity_method='canton_and_strict_bnf_fingerprint',v3_reference_years=a['reference_years'],
                   v3_reference_tier='two_exact_or_one_exact_plus_two_cross_regime_area',**{k:a[k] for k in CORE})
        if (y,cid) in new: raise ValueError('Existing key would be overwritten')
        new[y,cid]=row
    if any(new[k]!=v for k,v in old.items()) or not set(new)-set(old)<=set(roster):
        raise ValueError('Preservation or roster invariant failed')
    owners=defaultdict(set)
    for (y,cid),r in new.items():
        for rid in items(r,'source_row_ids'): owners[y,rid].add(cid)
    if any(len(v)>1 for v in owners.values()): raise ValueError('Shared source row')
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r)) or [
        'year','pdf_page','side','panel','panel_id','source_row_id','raw_name',
        'parse_status',*CORE,'mapped_cassini_id','secondary_status']
    def save(name, rr, f=None):
        f=f or fields
        write_csv(out/name,[{k:r.get(k,'') for k in f} for r in rr],f)
    save('secondary_row_audit.csv',rows)
    save('provisional_additions.csv',accepted)
    save('existing_value_conflicts.csv',[r for r in candidates if r['secondary_status']=='existing_value_conflict'])
    save('provisional_panel_v3.csv',[new[k] for k in sorted(new,key=lambda k:(k[0],int(k[1])))],list(panel[0]))
    save('missing_commune_years.csv',[r for k,r in roster.items() if k not in new],list(mapping[0]))
    save('unexpected_panel_keys.csv',[r for k,r in new.items() if k not in roster],list(panel[0]))
    summary=[]
    for y in sorted({k[0] for k in roster}):
        expected={k for k in roster if k[0]==y}; matched=expected&new.keys()
        summary.append(dict(year=y,reference_communes=len(expected),previous_matched=len(expected&old.keys()),
                            secondary_additions=len(matched-old.keys()),matched_communes=len(matched),
                            missing_communes=len(expected-matched),complete_core_matched=sum(None not in core(new[k]) for k in matched),
                            coverage_pct=round(100*len(matched)/len(expected),4)))
    write_csv(out/'coverage_summary.csv',summary)
    panel_summary=[]
    statuses=sorted({a['secondary_status'] for a in candidates})
    for pk in sorted(panels):
        rr=[r for r in candidates if panel_key(r)==pk]; counts=Counter(r['secondary_status'] for r in rr)
        q=queue.get(pk,{})
        panel_summary.append(dict(year=pk[0],pdf_page=pk[1],side=pk[2],panel=pk[3],
            primary_rows=q.get('combined_baseline_recovered_rows',''),geometry_rows=q.get('geometry_row_proposals',''),
            secondary_rows=len(rr),exact_primary_tuple=sum(r['primary_exact_tuple_count']>0 for r in rr),
            **{s:counts[s] for s in statuses}))
    write_csv(out/'panel_summary.csv',panel_summary, None if panel_summary else ['year','pdf_page','side','panel','secondary_rows'])
    (out/'run_metadata.json').write_text(json.dumps(dict(mapping_only=True,external_population_used=False,
        input_rows=len(panel),output_rows=len(new),secondary_candidates=len(candidates),
        statuses=dict(Counter(a['secondary_status'] for a in candidates)),
        note='Provisional; no existing data changed; primary comparison uses prior grouped audit.'),indent=2)+'\n')
    print(f'{len(panel)} -> {len(new)} rows; {len(accepted)} provisional additions')
    print(dict(Counter(a['secondary_status'] for a in candidates)))
    print(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=Path,default=EXP/'repeated_name_matching'/'provisional_panel_v3.csv')
    p.add_argument('--mapping',type=Path,default=EXP/'historical_mapping'/'commune_year_reference.csv')
    p.add_argument('--longitudinal',type=Path,default=EXP/'longitudinal_matching_recovered_pages')
    p.add_argument('--ordered',type=Path,default=EXP/'ordered_matching_recovered_pages')
    p.add_argument('--queue',type=Path,default=EXP/'targeted_review'/'panel_review_queue.csv')
    p.add_argument('--cache',type=Path,default=EXP/'masked_cache')
    p.add_argument('--output',type=Path,default=EXP/'secondary_reconciliation')
    run(p.parse_args())

if __name__=='__main__': main()
