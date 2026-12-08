#!/usr/bin/env python3
"""Resolve existing canton-conflict proposals using annual geographical mapping.

No external numerical data, OCR calls, imputation or changes to input rows.
All new identities remain provisional. Only the prior two-year exact tier is
eligible. Historical pseudo-canton ambiguity is deliberately left unresolved.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ocr_common import CORE, EXP, core, normalize_canton, read_csv, write_csv


def one_edit(a, b):
    """One substitution, insertion, deletion or adjacent transposition."""
    if a == b:
        return True
    if len(a) == len(b):
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    if len(a) > len(b):
        a, b = b, a
    return len(b) == len(a) + 1 and any(a == b[:i] + b[i+1:] for i in range(len(b)))


def resolve_canton(value, names):
    """Exact canonical names take precedence; ambiguous corrections veto."""
    label = normalize_canton(value)
    if not label:
        return set()
    if label in names:
        return names[label]
    near = [n for n in names if one_edit(label, n)]
    return names[near[0]] if len(near) == 1 else set()


def key(r, field='cassini_id'):
    return int(r['year']), str(r[field])


def ids(r):
    return set(json.loads(r.get('source_row_ids', '') or '[]'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--longitudinal', type=Path, default=EXP/'longitudinal_matching')
    p.add_argument('--mapping', type=Path, default=EXP/'historical_mapping'/'commune_year_reference.csv')
    p.add_argument('--output', type=Path, default=EXP/'geographical_matching')
    p.add_argument('--include-reserved', action='store_true',
                   help='Allow former holdout years after final evaluation')
    args = p.parse_args(argv)
    reserved_years = set() if args.include_reserved else {1881, 1885}
    if args.include_reserved:
        metadata = json.loads((args.longitudinal/'run_metadata.json').read_text(encoding='utf-8'))
        if not {1881, 1885} <= set(metadata['target_years']):
            raise ValueError('Run longitudinal matching with --include-reserved for both years first')
    panel = read_csv(args.longitudinal/'provisional_panel_v3.csv')
    audit = read_csv(args.longitudinal/'candidate_identity_audit.csv')
    mapping = read_csv(args.mapping)
    pindex = {key(r): r for r in panel}
    roster = {key(r): r for r in mapping}
    if len(pindex) != len(panel) or len(roster) != len(mapping):
        raise ValueError('Duplicate commune-year key in panel or mapping')
    if set(y for y, _ in pindex) != set(y for y, _ in roster):
        raise ValueError('Panel and mapping cover different years')
    if len({r['dep'] for r in mapping}) != 1 or not all(r['dep'] for r in mapping):
        raise ValueError('Expected one nonempty department in geographical mapping')
    if args.output.resolve() == args.longitudinal.resolve():
        raise ValueError('Use a separate output directory')
    canton_names = defaultdict(lambda: defaultdict(set))
    source_owners = defaultdict(set)
    current_fp = defaultdict(set)
    candidate_counts = Counter()
    audit_source_counts = Counter()
    for r in mapping:
        canton_names[int(r['year'])][normalize_canton(r['pct_name'])].add(r['deppct'])
    for r in panel:
        y, cid = key(r)
        for rid in ids(r): source_owners[y, rid].add(cid)
        fp = core(r)[:2]
        if None not in fp: current_fp[y, fp].add(cid)
    for r in audit:
        y = int(r['year'])
        if r['proposed_cassini_id']: candidate_counts[key(r, 'proposed_cassini_id')] += 1
        for rid in ids(r): audit_source_counts[y, rid] += 1
    proposals = []
    for a in audit:
        if a['status'] != 'canton_conflict_review': continue
        y, cid = key(a, 'proposed_cassini_id')
        ref = roster.get((y, cid))
        rec = dict(a, gay_commune_name=ref['com_name_prop'] if ref else '',
                   gay_canton_name=ref['pct_name_prop'] if ref else '',
                   gay_canton_id=ref['deppct'] if ref else '',
                   mapping_status='', geographical_status='')
        if ref is None:
            rec['mapping_status'] = 'outside_annual_roster'
        elif str(ref['pct_type']) != '1':
            rec['mapping_status'] = 'pseudo_canton_review'
        else:
            labels = json.loads(a['legacy_cantons'])
            names = canton_names[y]
            # Both original OCR canton and longitudinal canton must resolve to
            # the same unique official canton for the proposed Cassini ID.
            expected = {ref['deppct']}
            if labels and all(resolve_canton(c, names) == expected for c in labels) and \
                    resolve_canton(a['reference_canton'], names) == expected:
                rec['mapping_status'] = 'canton_mapping_agrees'
            else:
                rec['mapping_status'] = 'ambiguous_or_different_canton'
        k = core(a)
        if rec['mapping_status'] != 'canton_mapping_agrees':
            status = rec['mapping_status']
        elif a['reference_tier'] != 'two_year_exact' or len(set(json.loads(a['reference_years']))) < 2:
            status = 'insufficient_same_census_reference'
        elif a['structured_evidence'].lower() != 'true' or None in k or not ids(a):
            status = 'insufficient_structured_evidence'
        elif candidate_counts[y,cid] != 1 or (y,cid) in pindex:
            status = 'competing_or_existing_identity'
        elif current_fp[y,k[:2]] or any(source_owners[y,rid] or audit_source_counts[y,rid] != 1 for rid in ids(a)):
            status = 'occupied_or_ambiguous_source'
        elif y in reserved_years:
            status = 'reserved_year'
        else:
            status = 'eligible_provisional_addition'
        rec['geographical_status'] = status
        proposals.append(rec)
    # Veto any new mutually competing fingerprint or shared physical source.
    eligible = [r for r in proposals if r['geographical_status'] == 'eligible_provisional_addition']
    fp_counts = Counter((int(a['year']),core(a)[:2]) for a in eligible)
    rid_counts = Counter((int(a['year']),rid) for a in eligible for rid in ids(a))
    additions = []
    for a in eligible:
        y, cid = key(a,'proposed_cassini_id')
        if fp_counts[y,core(a)[:2]] != 1 or any(rid_counts[y,rid] != 1 for rid in ids(a)):
            a['geographical_status'] = 'competing_new_proposals'
            continue
        a['geographical_status'] = 'provisional_addition'
        additions.append(a)
    result = list(panel)
    for a in additions:
        r = {k:'' for k in panel[0]}
        r.update(year=a['year'],cassini_id=a['proposed_cassini_id'],
            n_candidate_rows='1', source_row_ids=a['source_row_ids'], source_images=a['source_images'],
            ocr_names=a['raw_names'], commune_cleaned=a['proposed_commune_name'],
            commune_raw_example=next(iter(json.loads(a['raw_names'])),''),
            all_core_present='True',validation_status='provisional_geographical_unverified',
            v3_origin='geographical_addition',v3_identity_method='population_area_exact_canton_mapping',
            v3_reference_years=a['reference_years'],v3_reference_tier=a['reference_tier'],
            **{k:a[k] for k in CORE})
        result.append(r)
    result.sort(key=lambda r:(int(r['year']),int(r['cassini_id'])))
    new_index = {key(r):r for r in result}
    assert len(new_index)==len(result)
    assert all(new_index[k]==r for k,r in pindex.items())
    assert all(key(r,'proposed_cassini_id') in roster for r in additions)
    out=args.output
    write_csv(out/'provisional_panel_v3.csv',result,list(panel[0]))
    fields=list(proposals[0]) if proposals else list(audit[0])+['gay_commune_name','gay_canton_name','gay_canton_id','mapping_status','geographical_status']
    write_csv(out/'canton_mapping_audit.csv',proposals,fields)
    write_csv(out/'provisional_additions.csv',additions,fields)
    write_csv(out/'missing_commune_years.csv',[r for k,r in roster.items() if k not in new_index],list(mapping[0]))
    write_csv(out/'unexpected_panel_keys.csv',[r for k,r in new_index.items() if k not in roster],list(panel[0]))
    summary=[]
    for y in sorted(set(k[0] for k in roster)):
        expected={k for k in roster if k[0]==y}; old={k for k in pindex if k[0]==y}; new={k for k in new_index if k[0]==y}
        matched=expected&new
        summary.append(dict(year=y,reference_communes=len(expected),previous_matched=len(expected&old),
            geographical_additions=len(new-old),matched_communes=len(matched),missing_communes=len(expected-new),
            unexpected_keys=len(new-expected),complete_core_matched=sum(None not in core(new_index[k]) for k in matched),
            coverage_pct=round(100*len(matched)/len(expected),4)))
    write_csv(out/'coverage_summary.csv',summary)
    (out/'run_metadata.json').write_text(json.dumps(dict(mapping=str(args.mapping),longitudinal=str(args.longitudinal),
        mapping_only=True,external_population_used=False,input_rows=len(panel),output_rows=len(result),
        statuses=dict(Counter(a['geographical_status'] for a in proposals)),
        original_rows_preserved=True,reserved_years=sorted(reserved_years),
        include_reserved=args.include_reserved),indent=2)+'\n')
    print(f'{len(panel)} -> {len(result)} provisional rows; {len(additions)} additions')
    print(dict(Counter(a['geographical_status'] for a in proposals)))
    print(out)


if __name__ == '__main__': main()
