#!/usr/bin/env python3
"""Offline, conservative longitudinal linkage of historical municipal OCR.

Uses the original provisional panel as silver-standard reference, excluding the
entire target year. Population regimes: 1878-82 / 1883-85. By default 1881 and
1885 are not used in matching or reference fitting; their original records are
preserved unchanged in the output. No fiscal values are imputed, no original
record is replaced, and no OCR/API calls are made. All additions are provisional.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

CORE = ('population', 'superficie_hectares', 'revenus_annuels_francs',
        'valeur_centime_francs', 'centimes_total')
YEARS = tuple(range(1878, 1886))
RESERVED = {1881, 1885}
BASE = Path('derived/situation_financiere')
EXP = BASE / 'experiment_ocr_v3'
INTEGER = re.compile(r'(?:\d+|\d{1,3}(?:,\s*\d{3})+|\d{1,3}(?: \d{3})+)\Z')
DECIMAL = re.compile(r'\d+(?:[,.]\s*\d{1,2})?\Z')
HEADING = re.compile(r'\b(?:TOTAL|TOTAUX|REPORT|REPORTER|CANTON|ARRONDISSEMENT|POPULATION|NOMS)\b', re.I)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def numeric(value, i, raw):
    s = str(value).strip().replace('\u00a0', ' ').replace('\u202f', ' ')
    if not s:
        return None
    if raw:
        if i == 3:
            if not DECIMAL.fullmatch(s): return None
            s = s.replace(',', '.').replace(' ', '')
        else:
            if not INTEGER.fullmatch(s): return None
            s = s.replace(',', '').replace(' ', '')
    try:
        v = Decimal(s)
        if not v.is_finite() or v < 0: return None
        if i != 3 and v != v.to_integral_value(): return None
        if i in (0, 1) and v <= 0: return None
        return format(v.normalize(), 'f')
    except (InvalidOperation, ValueError):
        return None


def core(row, raw=False, legacy_raw=False):
    names = ([f'raw_col_{i:02}' for i in range(2, 7)] if legacy_raw else
             [k + ('_raw' if raw else '') for k in CORE])
    return tuple(numeric(row.get(k, ''), i, raw or legacy_raw) for i, k in enumerate(names))


def fingerprint(row):
    k = core(row)
    return k[:2] if None not in k[:2] else None


def regime(y): return 0 if y <= 1882 else 1


def normalize_canton(s):
    s = ''.join(c for c in unicodedata.normalize('NFKD', s.upper()) if not unicodedata.combining(c))
    words = re.findall(r'[A-Z0-9]+', s)
    return ' '.join({'LEZ':'LES', 'ST':'SAINT', 'STE':'SAINTE'}.get(w,w) for w in words)


def panel_key(r): return (int(r['year']), int(r['pdf_page']), r['side'], r['panel'])


def unique_list(items): return sorted(set(x for x in items if x))


def js(items): return json.dumps(items, ensure_ascii=False, sort_keys=True)


def reference_for(target, panel, legacy, eligible):
    """References exclude target year and reserved years. Any competing ID in
    the observed reference universe vetoes a unique fingerprint, even when that
    competitor has only one observation. This is not a complete historical register.
    """
    same, all_area, owners, names = defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set)), defaultdict(set), defaultdict(Counter)
    canton_votes = defaultdict(lambda: defaultdict(set))
    for r in panel:
        y = int(r['year']); cid = r['cassini_id']
        if y == target or y not in eligible: continue
        fp = fingerprint(r)
        if fp is None: continue
        all_area[cid][fp[1]].add(y)
        names[cid][r['commune_cleaned']] += 1
        if regime(y) == regime(target):
            same[cid][fp].add(y); owners[fp].add(cid)
    # Only use canton context when source and reference record agree on ID and fingerprint.
    verified = {(int(r['year']), r['cassini_id']): fingerprint(r) for r in panel if int(r['year']) in eligible and int(r['year']) != target}
    for r in legacy:
        y = int(r['year']); cid = r['cassini_id']; ca = normalize_canton(r.get('canton',''))
        if y == target or y not in eligible or r.get('cm_status') != 'MATCH' or not ca: continue
        fp = fingerprint(r)
        if fp is not None and verified.get((y,cid)) == fp:
            canton_votes[cid][ca].add(y)
    ref = {}
    for cid, values in same.items():
        for fp, support in values.items():
            if len(owners[fp]) != 1: continue
            # Require strict consistency in the same census regime; conflicting
            # reference pairs are not resolved by a convenient majority.
            if len(values) != 1: continue
            cross = all_area[cid][fp[1]] - support
            area_consistent = len(all_area[cid]) == 1
            if len(support) >= 2:
                tier = 'two_year_exact'
            elif len(support) == 1 and len(cross) >= 2 and area_consistent:
                tier = 'one_year_plus_cross_regime_area'
            else: continue
            votes = canton_votes[cid]
            # Canton is an independent veto only when at least two reference
            # years consistently identify the same canton.
            stable_canton = next(iter(votes)) if len(votes) == 1 and len(next(iter(votes.values()))) >= 2 else ''
            ref[fp] = dict(cassini_id=cid, commune_cleaned=names[cid].most_common(1)[0][0],
                           reference_years=sorted(support), area_other_years=sorted(cross),
                           reference_tier=tier, reference_canton=stable_canton)
    return ref, owners


def run(args):
    panel = read_csv(args.panel); legacy = read_csv(args.candidates)
    eligible = set(YEARS) if args.include_reserved else set(YEARS)-RESERVED
    targets = sorted(set(args.year or eligible))
    if not set(targets) <= eligible: raise ValueError('Reserved years require --include-reserved')
    pindex = {}
    current_fp = defaultdict(set)
    source_owners = defaultdict(set)
    for r in panel:
        y = int(r['year']); cid = r['cassini_id']; key = (y,cid)
        if not cid or key in pindex: raise ValueError(f'Invalid/duplicate panel key: {key}')
        pindex[key] = r
        fp = fingerprint(r)
        if fp is not None: current_fp[y,fp].add(cid)
        for rid in json.loads(r.get('source_row_ids','') or '[]'):
            source_owners[y,rid].add(cid)
    if set(int(r['year']) for r in panel) != set(YEARS): raise ValueError('Expected all eight original panel years')

    # Candidate provenance is grouped only by panel and exact five-value tuple.
    # A legacy-only record is never automatically added. Its flattened HTML
    # may contain rowspan continuations, even if the numeric fields are valid.
    groups = defaultdict(list); legacy_by_core = defaultdict(list)
    invalid = Counter(); input_counts = Counter(); structured_panels = set()
    for r in legacy:
        y = int(r['year'])
        if y not in targets: continue
        pk = panel_key(r)
        parsed = core(r)
        if None not in parsed: legacy_by_core[pk,parsed].append(r)
        k = core(r, legacy_raw=True)
        if None in k or not r.get('commune_raw','').strip() or HEADING.search(r['commune_raw']):
            invalid[y,'legacy'] += 1; continue
        # When normalized fields exist, refuse disagreement with raw columns.
        if any(v is not None and v != k[i] for i,v in enumerate(parsed)):
            invalid[y,'legacy'] += 1; continue
        groups[pk,k].append(('legacy',r)); input_counts[y,'legacy'] += 1
        if parsed != k: legacy_by_core[pk,k].append(r)

    def ingest(rows, label):
        for r in rows:
            y = int(r['year'])
            if y not in targets: continue
            pk = panel_key(r); structured_panels.add(pk)
            k = core(r,raw=True)
            if None in k or HEADING.search(r.get('commune_raw','')):
                invalid[y,label] += 1; continue
            groups[pk,k].append((label,r)); input_counts[y,label] += 1

    if args.reconciliation.is_file():
        with zipfile.ZipFile(args.reconciliation) as z:
            for y in targets:
                for variant in ('baseline','masked'):
                    n = f'{y}/{variant}/municipal_candidates.csv'
                    if n in z.namelist():
                        ingest(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))),variant)
    else:
        for y in targets:
            for variant in ('baseline','masked'):
                p = args.reconciliation/str(y)/variant/'municipal_candidates.csv'
                if p.exists(): ingest(read_csv(p),variant)
    if args.recovery.exists(): ingest(read_csv(args.recovery),'recovered')
    else: raise FileNotFoundError(f'Missing recovery file: {args.recovery}')
    if args.masked.exists(): ingest(read_csv(args.masked),'masked')
    else: print(f'Optional masked pilot not present: {args.masked}')

    references = {}; reference_rows=[]; validation=[]; suspect=[]; audits=[]; additions=[]
    for y in targets:
        ref, owners = reference_for(y,panel,legacy,eligible); references[y]=ref
        for fp,rr in sorted(ref.items()):
            reference_rows.append(dict(target_year=y,population=fp[0],superficie_hectares=fp[1],**rr))
        # Silver-standard evaluation: use only existing target-year records,
        # without their ID as input. Disagreements are not asserted errors.
        for (yy,cid),r in pindex.items():
            if yy != y: continue
            fp=fingerprint(r); rr=ref.get(fp)
            status='no_reference' if rr is None else 'agrees' if rr['cassini_id']==cid else 'disagrees'
            validation.append(dict(year=y,original_cassini_id=cid,proposed_cassini_id=rr['cassini_id'] if rr else '',
                                   reference_tier=rr['reference_tier'] if rr else '',status=status,
                                   population=r['population'],superficie_hectares=r['superficie_hectares']))
            if status=='disagrees': suspect.append({**validation[-1], 'source_row_ids':r['source_row_ids']})

    # Deduplicate exact source IDs (masked pilot may also be in reconciliation).
    for (pk,k),records in sorted(groups.items()):
        y,page,side,col=pk; fp=k[:2]; ref=references[y]; rr=ref.get(fp)
        evidence={}
        for label,r in records:
            rid=r.get('source_row_id') or r.get('row_id')
            if not rid: raise ValueError('Missing source row ID')
            evidence[label,rid]=r
        labels=unique_list(label for label,_ in evidence)
        raw_names=unique_list(r.get('commune_raw','') for r in evidence.values())
        old_rows=legacy_by_core[pk,k]
        linked_ids=set().union(*(source_owners[y,r['row_id']] for r in old_rows)) if old_rows else set()
        original_match_ids=unique_list(r.get('cassini_id','') for r in old_rows if r.get('cm_status')=='MATCH')
        cantons=unique_list(normalize_canton(r.get('canton','')) for r in old_rows)
        structured=bool(set(labels)-{'legacy'})
        # Multiple fresh logical anchors with identical full values in one OCR
        # pass are not silently collapsed into a single physical observation.
        counts=Counter(label for label,_ in evidence if label!='legacy')
        duplicate_anchor=any(n>1 for n in counts.values()) or (counts['baseline'] and counts['recovered'])
        a=dict(year=y,pdf_page=page,side=side,panel=col,**dict(zip(CORE,k)),
               source_types=js(labels), source_row_ids=js(sorted(rid for _,rid in evidence)),
               source_images=js(unique_list(r.get('source_image','') for r in evidence.values())),
               raw_names=js(raw_names),legacy_match_ids=js(original_match_ids),legacy_cantons=js(cantons),
               original_source_owners=js(sorted(linked_ids)),proposed_cassini_id='',proposed_commune_name='',
               reference_tier='',reference_years='',area_other_years='',reference_canton='',status='',
               structured_evidence=structured)
        if not rr:
            a['status']='no_unique_stable_reference'; audits.append(a); continue
        cid=rr['cassini_id']; a.update(proposed_cassini_id=cid,proposed_commune_name=rr['commune_cleaned'],
              reference_tier=rr['reference_tier'],reference_years=js(rr['reference_years']),
              area_other_years=js(rr['area_other_years']),reference_canton=rr['reference_canton'])
        key=y,cid; old=pindex.get(key)
        if old is not None:
            a['status']='existing_key_same_values' if core(old)==k else 'existing_key_value_conflict'
        elif linked_ids-{cid} or current_fp[y,fp]-{cid}:
            a['status']='source_or_fingerprint_occupied_by_other_id'
        elif duplicate_anchor:
            a['status']='multiple_logical_anchors_review'
        elif rr['reference_canton'] and cantons and set(cantons)!={rr['reference_canton']}:
            a['status']='canton_conflict_review'
        elif not structured:
            a['status']='legacy_only_review'
        elif rr['reference_tier']!='two_year_exact':
            a['status']='single_population_reference_review'
        else:
            a['status']='provisional_addition_candidate'
        audits.append(a)

    # Do not choose among competing financial values or source panels for a
    # missing identity, even when one happens to have stronger OCR evidence.
    missing=defaultdict(list)
    for a in audits:
        cid=a['proposed_cassini_id']; key=a['year'],cid
        if cid and key not in pindex: missing[key].append(a)
    for key, rows in sorted(missing.items()):
        if len(rows)>1:
            for a in rows:
                if a['status']=='provisional_addition_candidate': a['status']='competing_source_or_values_review'
            continue
        a=rows[0]
        if a['status']!='provisional_addition_candidate': continue
        a['status']='provisional_addition'
        additions.append(a)

    # Original rows remain byte-for-byte unchanged at the field level. New
    # metadata columns make the unverified additions separately identifiable.
    result=[{**r,'v3_origin':'original_provisional','v3_identity_method':'original_name_match',
             'v3_reference_years':'','v3_reference_tier':''} for r in panel]
    for a in additions:
        r={k:'' for k in panel[0]}; r.update(year=str(a['year']),cassini_id=a['proposed_cassini_id'],
            n_candidate_rows='1',source_row_ids=a['source_row_ids'],source_images=a['source_images'],ocr_names=a['raw_names'],
            commune_cleaned=a['proposed_commune_name'],commune_raw_example=json.loads(a['raw_names'])[0] if json.loads(a['raw_names']) else '',
            all_core_present='True',validation_status='provisional_longitudinal_unverified',
            v3_origin='longitudinal_addition',v3_identity_method='population_area_exact',
            v3_reference_years=a['reference_years'],v3_reference_tier=a['reference_tier'],**{k:a[k] for k in CORE})
        result.append(r)
    result.sort(key=lambda r:(int(r['year']),r['cassini_id']))
    assert len({(r['year'],r['cassini_id']) for r in result})==len(result)
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'provisional_panel_v3.csv',result)
    write_csv(out/'candidate_identity_audit.csv',audits)
    write_csv(out/'provisional_additions.csv',additions,list(audits[0]) if audits else ['year','proposed_cassini_id'])
    write_csv(out/'existing_identity_conflicts.csv',suspect,list(validation[0])+['source_row_ids'] if validation else ['year','original_cassini_id'])
    write_csv(out/'reference_fingerprints.csv',reference_rows)
    write_csv(out/'cross_year_reference_validation.csv',validation)
    # Missing-key review is conditional on the observed IDs, NOT a historical register.
    write_csv(out/'missing_identity_proposals.csv',[a for rows in missing.values() for a in rows],list(audits[0]) if audits else ['year'])
    summary=[]
    for y in YEARS:
        vs=Counter(v['status'] for v in validation if v['year']==y)
        added=sum(a['year']==y for a in additions); before=sum(int(r['year'])==y for r in panel)
        review_keys={k for k,rs in missing.items() if k[0]==y and not any(a['status']=='provisional_addition' for a in rs)}
        summary.append(dict(year=y,role='linkage_target' if y in targets else 'unchanged',original_rows=before,
            reference_fingerprints=len(references.get(y,{})),silver_agrees=vs['agrees'],silver_disagrees=vs['disagrees'],silver_unresolved=vs['no_reference'],
            provisional_additions=added,missing_ids_with_review_proposals=len(review_keys),v3_rows=before+added,
            structured_candidate_groups=sum(a['year']==y and a['structured_evidence'] for a in audits),
            legacy_only_candidate_groups=sum(a['year']==y and not a['structured_evidence'] for a in audits),
            invalid_input_rows=sum(n for (yy,_),n in invalid.items() if yy==y)))
    write_csv(out/'year_summary.csv',summary)
    (out/'run_metadata.json').write_text(js(dict(eligible_years=sorted(eligible),target_years=targets,reserved_years=sorted(RESERVED),
       original_rows=len(panel),output_rows=len(result),input_counts={f'{y}:{s}':n for (y,s),n in input_counts.items()},
       note='Reference is provisional OCR, not independently validated; additions are review-only. No original row replaced.'))+'\n',encoding='utf-8')
    print('Year | Original | Added | Review IDs | V3 | Ref agree/disagree')
    for s in summary: print(f"{s['year']} | {s['original_rows']:8} | {s['provisional_additions']:5} | {s['missing_ids_with_review_proposals']:10} | {s['v3_rows']:4} | {s['silver_agrees']}/{s['silver_disagrees']}")
    print(f'Total {len(panel)} -> {len(result)}; {len(suspect)} existing identity disagreements; no OCR requests.\n{out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=Path,default=BASE/'econometric_export_v2/provisional_panel.csv')
    p.add_argument('--candidates',type=Path,default=BASE/'output/situation_financiere_commune_year_candidates.csv')
    p.add_argument('--reconciliation',type=Path,default=EXP/'geometry_ocr_audit')
    p.add_argument('--recovery',type=Path,default=EXP/'core_recovery/recovered_core_candidates.csv')
    p.add_argument('--masked',type=Path,default=EXP/'masked/municipal_candidates.csv')
    p.add_argument('--output',type=Path,default=EXP/'longitudinal_matching')
    p.add_argument('--year',nargs='+',type=int)
    p.add_argument('--include-reserved',action='store_true',help='Only after final holdout validation; include 1881 and 1885 as references/targets')
    run(p.parse_args())

if __name__=='__main__': main()
