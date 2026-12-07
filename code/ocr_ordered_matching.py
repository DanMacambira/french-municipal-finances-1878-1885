#!/usr/bin/env python3
"""Conservative name/canton and bracketed sequence linkage of BNF OCR.

Geographical names and IDs come from Gay; every numerical value and area
reference comes from BNF OCR. No fuzzy commune-name acceptance, numerical
imputation, replacement of old rows, or API calls. Proposed additions are
unverified. Previously reported identity-conflict panels are quarantined.
"""
from __future__ import annotations
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from ocr_longitudinal_matching_pilot import CORE, EXP, core, normalize_canton, read_csv, write_csv
from ocr_geographical_matching import one_edit


def key(r, field='cassini_id'):
    return int(r['year']), str(r[field])


def items(r, field):
    return json.loads(r.get(field, '') or '[]')


def words(s):
    # OCR dots, hyphens, ligatures and printed abbreviation marks.
    s = str(s).upper().replace('Œ', 'OE').replace('Æ', 'AE')
    return tuple(normalize_canton(s).split())


def compact(s):
    return ''.join(words(s))


def canton_words(s):
    return tuple(w for w in words(s) if w not in {'LE', 'LA', 'LES', 'L'})


def prefix(a, b):
    return bool(a) and len(a) < len(b) and b[:len(a)] == a


def canton_ids(label, names):
    q = canton_words(label)
    if not q:
        return set()
    exact = {cid for cid, v in names.items() if q == v}
    if exact:
        return exact
    abbreviated = {cid for cid, v in names.items()
                   if len(''.join(q)) >= 3 and prefix(q, v)}
    if abbreviated:
        return abbreviated
    # Match an abbreviated directional label (e.g. Boulogne Nord) only
    # when the first and final words agree. No substring matching.
    directional = {'NORD', 'SUD', 'EST', 'OUEST'}
    if len(q) == 2 and q[-1] in directional:
        result = {cid for cid, v in names.items()
                  if len(v) > 2 and v[0] == q[0] and v[-1] == q[-1]}
        if result:
            return result
    return {cid for cid, v in names.items()
            if len(''.join(q)) >= 5 and one_edit(' '.join(q), ' '.join(v))}


def name_ids(raw, roster_rows):
    w = words(raw)
    if not w:
        return set()
    s = ''.join(w)
    exact = {r['cassini_id'] for r in roster_rows if compact(r['com_name']) == s}
    if exact:
        return exact
    # Only a whole-word prefix; never a fuzzy commune-name match.
    if len(s) < 4:
        return set()
    return {r['cassini_id'] for r in roster_rows
            if prefix(w, words(r['com_name'])) or prefix(words(r['com_name']), w)}


def baseline_position(r):
    # One physical baseline HTML row is required for sequence linkage.
    found = set()
    for s in items(r, 'source_row_ids'):
        m = re.fullmatch(r'(\d{4}_p\d+_[^:]+):baseline:(\d+):(\d+):(\d+)', s)
        if m:
            found.add((m[1], int(m[2]), int(m[3]), int(m[4])))
    return next(iter(found)) if len(found) == 1 else None


def source_panel(s):
    m = re.match(r'^(\d{4})[-_]p(\d+)[-_](left|right|single)[-_](col\d+)', s)
    return (int(m[1]), int(m[2]), m[3], m[4]) if m else None


def panel_key(r):
    return int(r['year']), int(r['pdf_page']), r['side'], r['panel']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--longitudinal', type=Path, default=EXP/'longitudinal_matching_full')
    p.add_argument('--geographical', type=Path, default=EXP/'geographical_matching_full')
    p.add_argument('--mapping', type=Path, default=EXP/'historical_mapping'/'commune_year_reference.csv')
    p.add_argument('--output', type=Path, default=EXP/'ordered_matching')
    args = p.parse_args()
    if args.output.resolve() in {args.longitudinal.resolve(), args.geographical.resolve()}:
        raise ValueError('Use a new output directory')
    panel = read_csv(args.geographical/'provisional_panel_v3.csv')
    mapping = read_csv(args.mapping)
    audit = read_csv(args.longitudinal/'candidate_identity_audit.csv')
    conflicts = read_csv(args.longitudinal/'existing_identity_conflicts.csv')
    old = {key(r): r for r in panel}
    roster = {key(r): r for r in mapping}
    if len(old) != len(panel) or len(roster) != len(mapping):
        raise ValueError('Duplicate commune-year keys')
    if set(y for y, _ in old) != set(y for y, _ in roster):
        raise ValueError('Panel and mapping cover different years')
    if set(r['dep'] for r in mapping) != {'62'}:
        raise ValueError('Expected Pas-de-Calais reference')

    bad_keys = {key(r, col) for r in conflicts
                for col in ('original_cassini_id', 'proposed_cassini_id')}
    bad_panels = {s for r in conflicts for x in items(r, 'source_row_ids')
                  if (s := source_panel(x)) is not None}
    by_canton = defaultdict(list)
    canton_names = defaultdict(dict)
    for r in mapping:
        y, cid = key(r)
        by_canton[y, r['deppct']].append(r)
        canton_names[y][r['deppct']] = canton_words(r['pct_name'])
    # Unique annual order based on historical names. Alphabetical assumptions
    # are only used in a bracket where observed trusted anchors agree.
    ranks = {}
    for k, rr in by_canton.items():
        rr.sort(key=lambda r: (compact(r['com_name']), r['cassini_id']))
        ranks[k] = {r['cassini_id']: i for i, r in enumerate(rr)}

    areas = defaultdict(lambda: defaultdict(set))
    owners = defaultdict(set)
    occupied_fp = defaultdict(set)
    for r in panel:
        y, cid = key(r)
        for rid in items(r, 'source_row_ids'):
            owners[y, rid].add(cid)
        fp = core(r)[:2]
        if None not in fp:
            occupied_fp[y, fp].add(cid)
        # Only original BNF rows, excluding all known conflicts and their panels.
        if (r['v3_origin'] == 'original_provisional' and (y, cid) in roster
            and (y, cid) not in bad_keys
            and not any(source_panel(x) in bad_panels for x in items(r, 'source_row_ids'))
            and fp[1] is not None):
            areas[cid][fp[1]].add(y)

    def support(y, cid, area):
        observed = {v: ys - {y} for v, ys in areas[cid].items() if ys - {y}}
        # Require stable areas across at least two other original BNF years.
        return sorted(observed.get(area, set())) if len(observed) == 1 else []

    # Forbid provenance shared by multiple candidate groups, even if a
    # competing group is not otherwise eligible.
    row_counts = Counter((int(a['year']), x) for a in audit for x in items(a, 'source_row_ids'))
    proposals, table_rows, meta = [], defaultdict(list), {}
    for i, a in enumerate(audit):
        y = int(a['year'])
        labels = items(a, 'legacy_cantons')
        resolved = [canton_ids(x, canton_names[y]) for x in labels]
        ca = (next(iter(resolved[0])) if resolved and len(resolved[0]) == 1
              and all(x == resolved[0] for x in resolved) else '')
        rr = by_canton[y, ca]
        # All nonempty raw name readings must support one identity. If none
        # can be read, sequence may propose one but cannot override a name.
        raw = [s for s in items(a, 'raw_names') if words(s)]
        name_sets = [name_ids(s, rr) for s in raw]
        single = (next(iter(name_sets[0])) if name_sets and len(name_sets[0]) == 1
                  and all(x == name_sets[0] for x in name_sets) else '')
        vals = core(a)
        pos = baseline_position(a)
        row_ids = items(a, 'source_row_ids')
        anchor = ''
        if (a['status'] == 'existing_key_same_values' and a['reference_tier'] == 'two_year_exact'
            and ca and single and single == a['proposed_cassini_id']
            and (y, single) in old and (y, single) not in bad_keys
            and core(old[y, single]) == vals and panel_key(a) not in bad_panels
            and len(support(y, single, vals[1])) >= 2):
            anchor = single
        if pos:
            table_rows[pos[:3]].append((pos[3], i))
        possible = ''
        reason = ''
        if not ca:
            reason = 'unresolved_canton'
        elif panel_key(a) in bad_panels:
            reason = 'identity_conflict_panel'
        elif a['structured_evidence'].lower() != 'true' or None in vals or not row_ids:
            reason = 'insufficient_structured_core'
        elif any(owners[y, rid] or row_counts[y, rid] != 1 for rid in row_ids) \
            or items(a, 'original_source_owners') or occupied_fp[y, vals[:2]]:
            reason = 'occupied_or_ambiguous_source'
        else:
            possible = 'unassigned'
        meta[i] = dict(canton=ca, single=single, name_sets=name_sets, anchor=anchor,
                       vals=vals, eligible=bool(possible), reason=reason,
                       method='', cid='', years=[], bracket='')
        if not possible:
            continue
        if not single:
            meta[i]['reason'] = 'unresolved_name'
            continue
        if (y, single) in old or (y, single) in bad_keys:
            meta[i]['reason'] = 'existing_or_conflicted_identity'
            continue
        if a['proposed_cassini_id'] and a['proposed_cassini_id'] != single:
            meta[i]['reason'] = 'conflicting_fingerprint_identity'
            continue
        ref = roster[y, single]
        if ref['pct_type'] == '6':
            meta[i]['reason'] = 'pseudo_canton_review'
            continue
        years = support(y, single, vals[1])
        if len(years) < 2:
            meta[i]['reason'] = 'insufficient_area_reference'
            continue
        meta[i].update(method='historical_name_canton_bnf_area', cid=single, years=years,
                       reason='proposed')

    # Exact bracketed sequence: at least three consistent trusted anchors
    # in the same table and canton, and equal row/rank gap between adjacent
    # anchors. Every intervening row must have independent BNF area support.
    for table, rows in table_rows.items():
        rows.sort()
        if len({pos for pos, _ in rows}) != len(rows):
            continue
        by_ca = defaultdict(list)
        for j, (_, i) in enumerate(rows):
            t = meta[i]
            if t['anchor']:
                by_ca[t['canton']].append((j, t['anchor']))
        for ca, anchors in by_ca.items():
            y = int(audit[rows[anchors[0][0]][1]]['year'])
            rank = ranks[y, ca]
            if len(anchors) < 3 or any(rank[b] <= rank[a] for (_, a), (_, b) in zip(anchors, anchors[1:])):
                continue
            for (lo, left), (hi, right) in zip(anchors, anchors[1:]):
                if hi-lo <= 1 or rank[right]-rank[left] != hi-lo:
                    continue
                block = []
                for off, (_, i) in enumerate(rows[lo+1:hi], 1):
                    a, t = audit[i], meta[i]
                    ref = by_canton[y, ca][rank[left]+off]
                    cid = ref['cassini_id']
                    years = support(y, cid, t['vals'][1])
                    if (not t['eligible'] or t['canton'] != ca or ref['pct_type'] == '6'
                        or (y,cid) in old or (y,cid) in bad_keys or len(years)<2
                        or (a['proposed_cassini_id'] and a['proposed_cassini_id'] != cid)
                        or (t['cid'] and t['cid'] != cid)
                        or any(s and cid not in s for s in t['name_sets'])):
                        block = []
                        break
                    block.append((i, cid, years))
                for i, cid, years in block:
                    t = meta[i]
                    t['bracket'] = json.dumps([left,right])
                    t.update(method='bracketed_sequence_bnf_area' if not t['method'] else t['method'],
                             cid=cid, years=years, reason='proposed')
    # Resolve competing identities, physical sources and same fingerprint
    # among all proposals by rejecting every competitor, not first-wins.
    candidate_idx = [i for i,t in meta.items() if t['cid']]
    id_counts = Counter((int(audit[i]['year']),meta[i]['cid']) for i in candidate_idx)
    fp_counts = Counter((int(audit[i]['year']),meta[i]['vals'][:2]) for i in candidate_idx)
    for i,t in meta.items():
        a = audit[i]
        # Keep audit of every unassigned candidate, including quarantined panels.
        if items(a,'original_source_owners') or any(owners[int(a['year']), x] for x in items(a,'source_row_ids')):
            continue
        y = int(a['year'])
        if t['cid'] and (id_counts[y,t['cid']] != 1 or fp_counts[y,t['vals'][:2]] != 1):
            t['reason'] = 'competing_proposals'
        proposals.append(dict(a, mapping_canton_id=t['canton'], mapping_name_id=t['single'],
                              ordered_proposed_cassini_id=t['cid'], ordered_method=t['method'],
                              bnf_area_reference_years=json.dumps(t['years']),
                              bracket_anchor_ids=t['bracket'], ordered_status=t['reason']))
    accepted = [a for a in proposals if a['ordered_status'] == 'proposed']
    result = list(panel)
    for a in accepted:
        y = int(a['year'])
        cid = a['ordered_proposed_cassini_id']
        ref = roster[y,cid]
        row = dict.fromkeys(panel[0], '')
        row.update(year=a['year'],cassini_id=cid,n_candidate_rows='1',
                   source_row_ids=a['source_row_ids'],source_images=a['source_images'],
                   ocr_names=a['raw_names'],commune_cleaned=ref['com_name_prop'],
                   commune_raw_example=next(iter(items(a,'raw_names')), ''),
                   all_core_present='True',validation_status='provisional_ordered_unverified',
                   v3_origin='ordered_addition',v3_identity_method=a['ordered_method'],
                   v3_reference_years=a['bnf_area_reference_years'],v3_reference_tier='two_year_bnf_area',
                   **{k:a[k] for k in CORE})
        result.append(row)
    result.sort(key=lambda r: (int(r['year']),int(r['cassini_id'])))
    new = {key(r):r for r in result}
    assert len(new)==len(result)
    assert all(new[k]==r for k,r in old.items())
    assert all(key(r) in roster for r in result if key(r) not in old)
    seen = defaultdict(set)
    for r in result:
        for x in items(r,'source_row_ids'):
            seen[int(r['year']),x].add(r['cassini_id'])
    assert all(len(v)==1 for v in seen.values()), 'Shared source rows'
    out = args.output
    write_csv(out/'provisional_panel_v3.csv',result,list(panel[0]))
    fields = list(audit[0])+['mapping_canton_id','mapping_name_id','ordered_proposed_cassini_id',
                             'ordered_method','bnf_area_reference_years','bracket_anchor_ids','ordered_status']
    write_csv(out/'ordered_matching_audit.csv',proposals,fields)
    write_csv(out/'provisional_additions.csv',accepted,fields)
    write_csv(out/'missing_commune_years.csv',[r for k,r in roster.items() if k not in new],list(mapping[0]))
    write_csv(out/'unexpected_panel_keys.csv',[r for k,r in new.items() if k not in roster],list(panel[0]))
    write_csv(out/'quarantined_panels.csv',
              [dict(year=y,pdf_page=p,side=s,panel=c) for y,p,s,c in sorted(bad_panels)],
              ['year','pdf_page','side','panel'])
    summary = []
    for y in sorted({k[0] for k in roster}):
        expected={k for k in roster if k[0]==y}
        old_keys={k for k in old if k[0]==y}
        new_keys={k for k in new if k[0]==y}
        matched=expected&new_keys
        summary.append(dict(year=y,reference_communes=len(expected),previous_matched=len(expected&old_keys),
                            ordered_additions=len(new_keys-old_keys),matched_communes=len(matched),
                            missing_communes=len(expected-new_keys),unexpected_keys=len(new_keys-expected),
                            complete_core_matched=sum(None not in core(new[k]) for k in matched),
                            coverage_pct=round(100*len(matched)/len(expected),4)))
    write_csv(out/'coverage_summary.csv',summary)
    (out/'run_metadata.json').write_text(json.dumps(dict(mapping_only=True,external_population_used=False,
        original_rows_preserved=True,input_rows=len(panel),output_rows=len(result),
        quarantined_panels=len(bad_panels),methods=dict(Counter(a['ordered_method'] for a in accepted)),
        statuses=dict(Counter(a['ordered_status'] for a in proposals)),
        note='Proposals only; numerical fields copied from BNF audit. Area evidence is OCR silver standard.'),
        indent=2)+'\n',encoding='utf-8')
    print(f'{len(panel)} -> {len(result)} provisional rows; {len(accepted)} additions')
    print(dict(Counter(a['ordered_method'] for a in accepted)))
    print(dict(Counter(a['ordered_status'] for a in proposals)))
    print(out)


if __name__ == '__main__':
    main()
