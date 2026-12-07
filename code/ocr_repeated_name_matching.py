#!/usr/bin/env python3
"""Conservative second-pass linkage using repeated BNF names and values.

Uses annual historical mapping only for names/IDs/cantons. No external
population, imputation, fuzzy commune matching, or replacement of panel rows.
All additions are provisional. Requires the prior ordered matching checkpoint.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ocr_longitudinal_matching_pilot import CORE, EXP, core, read_csv, write_csv, regime
from ocr_ordered_matching import canton_ids, canton_words, words, source_panel, panel_key, key, items


def name_words(raw):
    # Printed fiscal annotation and inverted French article are not name tokens.
    raw = re.sub(r'\(\s*octroi\s*\)', '', raw, flags=re.I)
    m = re.search(r'\(\s*(le|la|les|l[\'\u2019]?)\s*\)\s*[.\s*]*$', raw, re.I)
    if m:
        raw = m.group(1) + ' ' + raw[:m.start()]
    return words(raw)


def name_candidates(raw, rows):
    q = name_words(raw)
    if not q or len(''.join(q)) < 3:
        return set()
    result = set()
    for r, n in rows:
        # Include prefixes even if a different commune has an exact short name.
        if ''.join(q) == ''.join(n) or (len(''.join(q)) >= 4 and len(q) < len(n) and n[:len(q)] == q):
            result.add(r['cassini_id'])
    return result


def single_source(a):
    ids = items(a, 'source_row_ids')
    # A legacy source and a structural source may describe the same row.
    # More than one fresh row in a single pass is ambiguous.
    structured = [s for s in ids if ':baseline:' in s or ':masked:' in s or ':recovered:' in s]
    counts = Counter(s.split(':')[1] for s in structured)
    return (len(ids) == len(set(ids)) and bool(structured)
            and all(n == 1 for n in counts.values())
            and not (counts['baseline'] and counts['recovered']))


def run(args):
    panel = read_csv(args.ordered/'provisional_panel_v3.csv')
    mapping = read_csv(args.mapping)
    audit = read_csv(args.longitudinal/'candidate_identity_audit.csv')
    conflicts = read_csv(args.longitudinal/'existing_identity_conflicts.csv')
    quarantine = read_csv(args.ordered/'quarantined_panels.csv')
    old = {key(r): r for r in panel}
    roster = {key(r): r for r in mapping}
    if len(old) != len(panel) or len(roster) != len(mapping):
        raise ValueError('Duplicate panel or roster keys')
    if {y for y,_ in old} != {y for y,_ in roster}:
        raise ValueError('Panel and mapping cover different years')
    if len({r['dep'] for r in mapping}) != 1:
        raise ValueError('Run one department at a time')
    bad_keys = {key(r,c) for r in conflicts for c in ('original_cassini_id','proposed_cassini_id') if r[c]}
    bad_panels = {panel_key(r) for r in quarantine}
    bad_panels.update(s for r in conflicts for rid in items(r,'source_row_ids') if (s:=source_panel(rid)))
    by_year = defaultdict(list); by_canton = defaultdict(list); canton_names = defaultdict(dict)
    for r in mapping:
        y,cid = key(r)
        n = name_words(r['com_name'])
        by_year[y].append((r,n)); by_canton[y,r['deppct']].append((r,n))
        canton_names[y][r['deppct']] = canton_words(r['pct_name'])
    owners = defaultdict(set); occupied_fp = defaultdict(set)
    for r in panel:
        y,cid = key(r)
        for rid in items(r,'source_row_ids'):
            owners[y,rid].add(cid)
        fp = core(r)[:2]
        if None not in fp:
            occupied_fp[y,fp].add(cid)
    source_counts = Counter((int(a['year']),rid) for a in audit for rid in items(a,'source_row_ids'))
    # Resolve names independently of the longitudinal fingerprint. For missing
    # canton context, require a unique full/whole-word name in the department.
    # Existing unresolvable labels are not treated as missing context.
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def lookup(y, ca, raw):
        return name_candidates(raw, by_canton[y,ca] if ca else by_year[y])
    meta = []
    for a in audit:
        y = int(a['year']); fp = core(a)[:2]; vals = core(a)
        labels = items(a,'legacy_cantons')
        cas = [canton_ids(x,canton_names[y]) for x in labels]
        ca = next(iter(cas[0])) if cas and len(cas[0])==1 and all(c==cas[0] for c in cas) else ''
        raw = [x for x in items(a,'raw_names') if name_words(x)]
        ns = [lookup(y,ca,x) for x in raw]
        cid = next(iter(ns[0])) if ns and len(ns[0])==1 and all(n==ns[0] for n in ns) else ''
        rid = items(a,'source_row_ids')
        occupied = set().union(*(owners[y,x] for x in rid), set(items(a,'original_source_owners')))
        reason = ''
        if panel_key(a) in bad_panels:
            reason = 'quarantined_panel'
        elif not a['structured_evidence'].lower()=='true' or None in vals or not single_source(a) or any(source_counts[y,x]!=1 for x in rid):
            reason = 'ambiguous_or_incomplete_structure'
        elif labels and not ca:
            reason = 'unresolved_canton'
        elif not cid:
            reason = 'unresolved_name'
        elif (y,cid) in bad_keys or roster[y,cid]['pct_type']=='6':
            reason = 'conflicted_identity_or_pseudo_canton'
        elif a['proposed_cassini_id'] and a['proposed_cassini_id']!=cid:
            reason = 'conflicting_fingerprint'
        elif occupied-{cid} or occupied_fp[y,fp]-{cid}:
            reason = 'occupied_by_other_identity'
        elif (y,cid) in old and core(old[y,cid])!=vals:
            reason = 'existing_value_conflict'
        meta.append(dict(y=y,cid=cid,canton=ca,fp=fp,values=vals,occupied=occupied,reason=reason))

    # Original panel and independent raw-name/canton observations are the
    # only reference sources. No recursive use of proposed additions.
    references = defaultdict(lambda: defaultdict(set))
    named_refs = defaultdict(lambda: defaultdict(set))
    for r in panel:
        y,cid=key(r); fp=core(r)[:2]
        if (r['v3_origin']=='original_provisional' and (y,cid) in roster and (y,cid) not in bad_keys
            and None not in fp and not any(source_panel(x) in bad_panels for x in items(r,'source_row_ids'))):
            references[cid][y].add(fp)
    for t in meta:
        # Only explicit mapped canton observations can establish new references.
        # Missing-canton targets never become anchors in this pass.
        if not t['reason'] and t['canton']:
            references[t['cid']][t['y']].add(t['fp'])
            named_refs[t['cid']][t['y']].add(t['fp'])
    fingerprint_owners=defaultdict(set)
    for cid, years in references.items():
        for y, fps in years.items():
            for fp in fps:
                fingerprint_owners[regime(y),fp].add(cid)

    proposals=[]
    # Competing rows for a name in a target year are rejected together,
    # including rows with insufficient reference support.
    competition=Counter((t['y'],t['cid']) for t in meta if t['cid'] and not t['reason'])
    for a,t in zip(audit,meta):
        y,cid,fp=t['y'],t['cid'],t['fp']
        if t['occupied'] or (cid and (y,cid) in old and core(old[y,cid])==t['values']):
            continue
        reason=t['reason']; exact=[]; areas=[]; named=[]; method=''
        if not reason:
            other={yy: v for yy,v in references[cid].items() if yy!=y}
            same={yy:v for yy,v in other.items() if regime(yy)==regime(y)}
            if any(len(v)!=1 for v in other.values()):
                reason='ambiguous_reference_year'
            elif any(next(iter(v))[1]!=fp[1] for v in other.values()):
                reason='inconsistent_bnf_area'
            elif any(v!={fp} for v in same.values()):
                reason='inconsistent_same_regime_population'
            else:
                exact=sorted(yy for yy,v in same.items() if v=={fp})
                areas=sorted(yy for yy,v in other.items() if regime(yy)!=regime(y) and next(iter(v))[1]==fp[1])
                named=sorted(yy for yy,v in named_refs[cid].items() if yy!=y and v=={fp} and regime(yy)==regime(y))
                if competition[y,cid]!=1:
                    reason='competing_target_rows'
                elif fingerprint_owners[regime(y),fp]-{cid}:
                    reason='competing_reference_fingerprint'
                elif not (len(exact)>=2 or (len(exact)>=1 and len(areas)>=2)):
                    reason='insufficient_independent_bnf_reference'
                else:
                    method='repeated_name_canton_bnf' if t['canton'] else 'unique_name_bnf_fingerprint'
                    reason='proposed'
        proposals.append(dict(a,mapped_cassini_id=cid,mapped_canton_id=t['canton'],
            repeat_exact_years=json.dumps(exact),repeat_cross_regime_area_years=json.dumps(areas),
            repeat_named_exact_years=json.dumps(named),repeat_method=method,repeat_status=reason))
    proposed=[a for a in proposals if a['repeat_status']=='proposed']
    fps=Counter((int(a['year']),core(a)[:2]) for a in proposed)
    keys=Counter((int(a['year']),a['mapped_cassini_id']) for a in proposed)
    for a in proposed:
        y=int(a['year']); cid=a['mapped_cassini_id']
        if (y,cid) in old or keys[y,cid]!=1 or fps[y,core(a)[:2]]!=1:
            a['repeat_status']='competing_or_existing_target'
    accepted=[a for a in proposals if a['repeat_status']=='proposed']
    result=list(panel)
    for a in accepted:
        y=int(a['year']); cid=a['mapped_cassini_id']; ref=roster[y,cid]
        row=dict.fromkeys(panel[0],'')
        row.update(year=a['year'],cassini_id=cid,n_candidate_rows='1',source_row_ids=a['source_row_ids'],
            source_images=a['source_images'],ocr_names=a['raw_names'],commune_cleaned=ref['com_name_prop'],
            commune_raw_example=next(iter(items(a,'raw_names')),''),all_core_present='True',
            validation_status='provisional_repeated_name_unverified',v3_origin='repeated_name_addition',
            v3_identity_method=a['repeat_method'],v3_reference_years=a['repeat_exact_years'],
            v3_reference_tier='two_exact_or_one_exact_plus_two_cross_regime_area',**{k:a[k] for k in CORE})
        result.append(row)
    result.sort(key=lambda r:(int(r['year']),int(r['cassini_id'])))
    new={key(r):r for r in result}
    if len(new)!=len(result) or any(new[k]!=r for k,r in old.items()):
        raise ValueError('Duplicate key or existing record modified')
    seen=defaultdict(set)
    for r in result:
        for rid in items(r,'source_row_ids'):
            seen[int(r['year']),rid].add(r['cassini_id'])
    if any(len(v)!=1 for v in seen.values()):
        raise ValueError('Shared source row')
    if not set(new)-set(old)<=set(roster):
        raise ValueError('New key outside historical mapping')
    out=args.output
    if out.resolve() in {args.ordered.resolve(),args.longitudinal.resolve(),args.mapping.parent.resolve()}:
        raise ValueError('Use a separate output directory')
    fields=list(audit[0])+['mapped_cassini_id','mapped_canton_id','repeat_exact_years','repeat_cross_regime_area_years',
        'repeat_named_exact_years','repeat_method','repeat_status']
    write_csv(out/'provisional_panel_v3.csv',result,list(panel[0]))
    write_csv(out/'provisional_additions.csv',accepted,fields)
    write_csv(out/'repeated_name_audit.csv',proposals,fields)
    write_csv(out/'missing_commune_years.csv',[r for k,r in roster.items() if k not in new],list(mapping[0]))
    write_csv(out/'unexpected_panel_keys.csv',[r for k,r in new.items() if k not in roster],list(panel[0]))
    summary=[]
    for y in sorted(by_year):
        expected={k for k in roster if k[0]==y}; matched=expected&new.keys()
        summary.append(dict(year=y,reference_communes=len(expected),previous_matched=len(expected&old.keys()),
            repeated_name_additions=len(matched-old.keys()),matched_communes=len(matched),missing_communes=len(expected-matched),
            unexpected_keys=sum(k[0]==y and k not in roster for k in new),
            complete_core_matched=sum(None not in core(new[k]) for k in matched),coverage_pct=round(100*len(matched)/len(expected),4)))
    write_csv(out/'coverage_summary.csv',summary)
    (out/'run_metadata.json').write_text(json.dumps(dict(mapping_only=True,external_population_used=False,
        input_rows=len(panel),output_rows=len(result),methods=dict(Counter(a['repeat_method'] for a in accepted)),
        statuses=dict(Counter(a['repeat_status'] for a in proposals)),
        note='Non-recursive, provisional identity recovery; all numerical fields copied from BNF candidate audit.'),indent=2)+'\n')
    print(f'{len(panel)} -> {len(result)} provisional rows; {len(accepted)} additions')
    print(dict(Counter(a['repeat_method'] for a in accepted)))
    print(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--longitudinal',type=Path,default=EXP/'longitudinal_matching_recovered_pages')
    p.add_argument('--ordered',type=Path,default=EXP/'ordered_matching_recovered_pages')
    p.add_argument('--mapping',type=Path,default=EXP/'historical_mapping'/'commune_year_reference.csv')
    p.add_argument('--output',type=Path,default=EXP/'repeated_name_matching')
    run(p.parse_args())


if __name__=='__main__':
    main()
