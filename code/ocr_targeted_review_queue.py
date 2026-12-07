#!/usr/bin/env python3
"""Build an offline, read-only review queue from BNF OCR and mapping audits.

No OCR requests, masking, matching changes, imputation or production writes.
A panel may contain missing municipalities, but counts and hints are not truth.
All paths are relative to the selected experiment directory unless overridden.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CORE = ('population', 'superficie_hectares', 'revenus_annuels_francs',
        'valeur_centime_francs', 'centimes_total')
PANEL_RE = re.compile(r'^p(\d+)_(left|right|single)_(col\d+)_(\d+)dpi$')
SOURCE_RE = re.compile(r'^(\d{4})[-_]p(\d+)[-_](left|right|single)[-_](col\d+)')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def js(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def items(r, col):
    v = json.loads(r.get(col) or '[]')
    if not isinstance(v, list):
        raise ValueError(f'Expected a JSON array in {col}')
    return v


def key(r, col='cassini_id'):
    return int(r['year']), str(r[col])


def panel_key(r):
    return int(r['year']), int(r['pdf_page']), r['side'], r['panel']


def manifest_key(r):
    m = PANEL_RE.fullmatch(r['panel'])
    if not m:
        raise ValueError(f'Unrecognised panel name: {r["panel"]}')
    return int(r['year']), int(m[1]), m[2], m[3]


def source_panel(s):
    m = SOURCE_RE.match(s)
    if not m:
        raise ValueError(f'Unrecognised source row ID: {s}')
    return int(m[1]), int(m[2]), m[3], m[4]


def label(k):
    return f'{k[0]}_p{k[1]:04d}_{k[2]}_{k[3]}'


def integer(v):
    return int(v) if v not in ('', None) else None


def yes(v):
    return str(v).strip().lower() == 'true'


def unique(rows, getkey, what):
    result = {}
    for r in rows:
        k = getkey(r)
        if k in result:
            raise ValueError(f'Duplicate {what}: {k}')
        result[k] = r
    return result


def run(args):
    exp = args.experiment_dir
    repeat_dir = exp / args.repeated
    long_dir = exp / args.longitudinal
    ordered_dir = exp / args.ordered
    out = args.output or exp / 'targeted_review'
    protected = [repeat_dir, long_dir, ordered_dir, exp/'historical_mapping',
                 exp/'core_recovery', exp/'geometry_ocr_audit']
    if any(out.resolve() == p.resolve() or p.resolve() in out.resolve().parents
           for p in protected) or out.resolve() == exp.resolve():
        raise ValueError('Choose a separate output directory')
    panel = unique(read(repeat_dir/'provisional_panel_v3.csv'), key, 'panel key')
    roster = unique(read(exp/'historical_mapping'/'commune_year_reference.csv'), key, 'roster key')
    audit = read(long_dir/'candidate_identity_audit.csv')
    repeat = unique(read(repeat_dir/'repeated_name_audit.csv'),
                    lambda r: (int(r['year']), tuple(sorted(items(r,'source_row_ids')))),
                    'repeated-name source group')
    conflicts = read(long_dir/'existing_identity_conflicts.csv')
    quarantine = {panel_key(r) for r in read(ordered_dir/'quarantined_panels.csv')}
    if len({r['dep'] for r in roster.values()}) != 1:
        raise ValueError('Run one department at a time')
    years = sorted({y for y,_ in roster})
    if {y for y,_ in panel} != set(years) or {int(r['year']) for r in audit} != set(years):
        raise ValueError('Panel, mapping and audit must cover the same years')
    missing = set(roster) - set(panel)
    unexpected = set(panel) - set(roster)
    matched = set(panel) & set(roster)
    provided_missing = {key(r) for r in read(repeat_dir/'missing_commune_years.csv')}
    if missing != provided_missing:
        raise ValueError('Stale missing-commune output: rerun repeated-name matching')
    owners = defaultdict(set)
    panel_keys = defaultdict(set)
    images = defaultdict(set)
    incomplete = defaultdict(set)
    unexpected_by_panel = defaultdict(set)
    conflict_keys = defaultdict(set)
    bad_keys = set()
    for r in conflicts:
        k = key(r, 'original_cassini_id')
        bad_keys.add(k)
        if r['proposed_cassini_id']:
            bad_keys.add(key(r, 'proposed_cassini_id'))
        for s in items(r,'source_row_ids'):
            conflict_keys[source_panel(s)].add(k)
    all_panels = set(quarantine) | set(conflict_keys)
    for k,r in panel.items():
        for s in items(r,'source_row_ids'):
            owners[k[0],s].add(k)
            pk = source_panel(s)
            if pk[0] != k[0]:
                raise ValueError(f'Cross-year source ID: {s}')
            panel_keys[pk].add(k)
            all_panels.add(pk)
            if k in unexpected:
                unexpected_by_panel[pk].add(k)
            if any(not str(r[c]).strip() for c in CORE):
                incomplete[pk].add(k)
        for im in items(r,'source_images'):
            # Associate by filename, not by all source panels on a merged row.
            m = PANEL_RE.fullmatch(Path(im).stem)
            if m:
                images[k[0],int(m[1]),m[2],m[3]].add(im)
    if any(len(v)>1 for v in owners.values()):
        raise ValueError('One source row is assigned to multiple panel keys')
    # Distinct unassigned audit groups, not physical rows or verified missing IDs.
    candidates = defaultdict(list)
    direct = defaultdict(set)
    linked_panels = defaultdict(set)
    candidate_rows = []
    seen_groups = set()
    for a in audit:
        pk = panel_key(a)
        all_panels.add(pk)
        images[pk].update(items(a,'source_images'))
        ids = tuple(sorted(items(a,'source_row_ids')))
        g = (pk[0], ids)
        if not ids or g in seen_groups:
            raise ValueError(f'Empty or repeated candidate source group: {g}')
        seen_groups.add(g)
        if any(source_panel(s) != pk for s in ids):
            raise ValueError(f'Candidate sources do not agree with panel: {g}')
        if any(owners[pk[0],s] for s in ids):
            continue
        rep = repeat.get(g, {})
        explicit = {a.get('proposed_cassini_id',''),rep.get('mapped_cassini_id','')}
        ids_missing = {(pk[0],cid) for cid in explicit if (pk[0],cid) in missing}
        for k in ids_missing:
            direct[pk].add(k)
            linked_panels[k].add(pk)
        row = dict(year=pk[0], pdf_page=pk[1], side=pk[2], panel=pk[3],
                   source_row_ids=js(ids), raw_names=a['raw_names'],
                   longitudinal_status=a['status'], repeat_status=rep.get('repeat_status',''),
                   proposed_cassini_id=a.get('proposed_cassini_id',''),
                   mapped_cassini_id=rep.get('mapped_cassini_id',''),
                   candidate_missing_ids=js(sorted(cid for _,cid in ids_missing)),
                   structured_evidence=a['structured_evidence'],
                   **{c:a[c] for c in CORE})
        candidates[pk].append(row)
        candidate_rows.append(row)
    if set(repeat)-seen_groups:
        raise ValueError('Repeated-name audit and longitudinal audit are inconsistent')
    # Canton hints are contextual, not a row-location assignment. Do not use
    # conflicted keys or quarantined panels to establish canton membership.
    canton_panels = defaultdict(dict)
    for pk, keys in panel_keys.items():
        if pk in quarantine or pk in conflict_keys:
            continue
        counts = Counter(roster[k]['deppct'] for k in keys & matched if k not in bad_keys)
        for ca,n in counts.items():
            if ca:
                canton_panels[pk[0],ca][pk] = n
    location_rows = []
    canton_hints = defaultdict(set)
    for k in sorted(missing):
        r = roster[k]
        locations = sorted(linked_panels[k])
        hints = canton_panels[k[0],r['deppct']]
        for pk in hints:
            if not locations:
                canton_hints[pk].add(k)
        location_rows.append(dict(year=k[0],cassini_id=k[1],commune=r['com_name_prop'],
             canton_id=r['deppct'],canton=r['pct_name_prop'],
             location_status='explicit_candidate_link' if locations else ('canton_context_only' if hints else 'unlocated'),
             candidate_panels=js([label(pk) for pk in locations]),
             canton_context_panels=js([{'panel':label(pk),'matched_canton_anchors':n}
                 for pk,n in sorted(hints.items(),key=lambda x:(-x[1],x[0]))])))
    # Geometry is used only as a screen after structural recovery. It does not
    # certify a safe mask. The full local run requires current diagnostics.
    diag = {}
    for y in years:
        path = exp/'geometry_ocr_audit'/str(y)/'panel_audit.csv'
        cp = exp/'core_recovery'/str(y)/'panel_summary.csv'
        if not path.is_file() or not cp.is_file():
            if args.allow_incomplete_diagnostics:
                continue
            raise FileNotFoundError(f'Missing diagnostics for {y}: {path} or {cp}')
        g = unique(read(path),manifest_key,'geometry audit panel')
        c = unique(read(cp),manifest_key,'core recovery panel')
        if set(g) != set(c):
            raise ValueError(f'Geometry and recovery inventories differ for {y}')
        for pk,r in g.items():
            if pk[0]!=y:
                raise ValueError(f'Unexpected year in diagnostic: {pk}')
            cr=c[pk]
            for col in ('geometry_status','geometry_rows','baseline_status'):
                if r[col] != cr[col]:
                    raise ValueError(f'Stale core recovery for {pk}: {col}')
            if r['baseline_status']=='parsed' and integer(r['baseline_rows'])!=integer(cr['baseline_rows']):
                raise ValueError(f'Stale baseline counts for {pk}')
            if integer(cr['combined_core_proposals']) != integer(cr['baseline_rows'])+integer(cr['recovered_core_proposals']):
                raise ValueError(f'Invalid recovery count for {pk}')
            diag[pk]=(r,cr)
    if not args.allow_incomplete_diagnostics and all_panels-set(diag):
        raise ValueError('Matching outputs include panels absent from current diagnostic inventory: '+
                         ', '.join(label(k) for k in sorted(all_panels-set(diag))))
    all_panels.update(diag)
    queue=[]
    for pk in sorted(all_panels):
        r,cr=diag.get(pk,({},{}))
        n=integer(r.get('geometry_rows'))
        combined=integer(cr.get('combined_core_proposals'))
        masked=integer(r.get('masked_rows')) if r.get('masked_status')=='parsed' else None
        best=max(combined,masked or 0) if combined is not None else None
        geom_ok=(r.get('geometry_status')=='review_proposed_rows' and yes(r.get('geometry_hash_ok'))
            and not integer(r.get('partial_core_rows')) and not integer(r.get('outside_support_bands'))
            and 'uncertain_geometry_rows' not in r.get('flags',''))
        gap=max(0,n-best) if geom_ok and n is not None and best is not None else None
        unassigned=len(candidates[pk]); linked=len(direct[pk]); inc=len(incomplete[pk]); con=len(conflict_keys[pk]); extra=len(unexpected_by_panel[pk])
        reasons=[]
        if gap: reasons.append('geometry_count_exceeds_best_cached_pass')
        if combined==0: reasons.append('no_baseline_or_recovered_core_candidates')
        if inc: reasons.append('incomplete_existing_core')
        if con or pk in quarantine: reasons.append('identity_conflict_or_quarantine')
        if extra: reasons.append('unexpected_existing_keys')
        if unassigned: reasons.append('unassigned_cached_candidates')
        if not r: reasons.append('diagnostics_unavailable')
        elif not geom_ok: reasons.append('geometry_not_fully_supported')
        if canton_hints[pk]: reasons.append('missing_canton_context_only')
        # Prioritise distinct workflows, not an additive score presented as a
        # predicted gain. A known conflict needs visual review, even if a gap
        # also exists. Existing OCR candidates can be reviewed without paying.
        if con or pk in quarantine:
            priority=1; action='inspect_identity_alignment_before_reextract'
        elif gap or combined==0:
            priority=2; action='inspect_extraction_gap_before_reextract'
        elif inc or extra:
            priority=3; action='inspect_existing_values_or_identity'
        elif unassigned:
            priority=4; action='review_cached_candidates_first'
        elif not r or not geom_ok:
            priority=5; action='inspect_geometry_or_missing_diagnostics'
        elif canton_hints[pk]:
            priority=6; action='locate_missing_communes_in_printed_table'
        else:
            priority=7; action='no_specific_recovery_signal'
        queue.append(dict(year=pk[0],pdf_page=pk[1],side=pk[2],panel=pk[3],panel_id=label(pk),
            priority=priority,review_action=action,source_images=js(sorted(images[pk])),
            existing_matched_keys=len(panel_keys[pk]&matched),unassigned_candidate_groups=unassigned,
            explicit_missing_key_hints=linked,canton_context_only_keys=len(canton_hints[pk]),
            incomplete_existing_keys=inc,identity_conflict_keys=con,unexpected_existing_keys=extra,
            quarantined=pk in quarantine,diagnostic_available=bool(r),geometry_fully_supported=geom_ok,
            geometry_row_proposals=n,baseline_rows=integer(cr.get('baseline_rows')),
            structural_recovery_rows=integer(cr.get('recovered_core_proposals')),
            combined_baseline_recovered_rows=combined,masked_rows=masked,
            positive_geometry_count_gap=gap,reason_flags=';'.join(reasons)))
    queue.sort(key=lambda r:(r['priority'],-(r['positive_geometry_count_gap'] or 0),
                            -r['identity_conflict_keys'],-r['explicit_missing_key_hints'],
                            -r['unassigned_candidate_groups'],-r['incomplete_existing_keys'],
                            r['year'],r['pdf_page'],r['side'],r['panel']))
    for i,r in enumerate(queue,1): r['review_rank']=i
    summary=[]
    for y in years:
        rows=[r for r in queue if r['year']==y]
        keys={k for k in missing if k[0]==y}
        summary.append(dict(year=y,reference_keys=sum(k[0]==y for k in roster),
            matched_keys=sum(k[0]==y for k in matched),missing_keys=len(keys),
            missing_keys_with_explicit_candidate_link=sum(bool(linked_panels[k]) for k in keys),
            missing_keys_with_canton_context_only=sum(not linked_panels[k] and bool(canton_panels[y,roster[k]['deppct']]) for k in keys),
            missing_keys_unlocated=sum(not linked_panels[k] and not canton_panels[y,roster[k]['deppct']] for k in keys),
            unassigned_candidate_groups=sum(r['unassigned_candidate_groups'] for r in rows),
            panels=len(rows),panels_with_diagnostics=sum(r['diagnostic_available'] for r in rows),
            panels_with_positive_geometry_gap=sum(bool(r['positive_geometry_count_gap']) for r in rows),
            panels_needing_alignment_review=sum(r['priority']==1 for r in rows)))
    out.mkdir(parents=True,exist_ok=True)
    write(out/'panel_review_queue.csv',queue,['review_rank']+[k for k in queue[0] if k!='review_rank'])
    write(out/'missing_location_hints.csv',location_rows,['year','cassini_id','commune','canton_id','canton','location_status','candidate_panels','canton_context_panels'])
    write(out/'unassigned_candidates.csv',candidate_rows,['year','pdf_page','side','panel','source_row_ids','raw_names','longitudinal_status','repeat_status','proposed_cassini_id','mapped_cassini_id','candidate_missing_ids','structured_evidence',*CORE])
    write(out/'year_summary.csv',summary,list(summary[0]))
    (out/'run_metadata.json').write_text(json.dumps(dict(department=next(iter(roster.values()))['dep'],
        input_panel_keys=len(panel),historically_matched=len(matched),missing_keys=len(missing),
        unexpected_keys=len(unexpected),unassigned_candidate_groups=len(candidate_rows),
        explicit_missing_key_hints=sum(bool(v) for v in linked_panels.values()),
        panels=len(queue),panels_with_diagnostics=len(diag),diagnostics_complete=all_panels<=set(diag),
        priority_counts=dict(Counter(r['review_action'] for r in queue)),ocr_requests=0,
        note='Review priorities only. Candidate links and canton context do not establish true row locations. Geometry gaps are not confirmed missing rows. No numerical data imported from mapping.'),indent=2)+'\n')
    print(f'{len(matched)}/{len(roster)} historically matched; {len(missing)} missing; {len(candidate_rows)} unassigned candidate groups')
    print(f'{sum(bool(v) for v in linked_panels.values())} missing keys have explicit candidate links; {len(diag)}/{len(queue)} panels have diagnostics')
    print('No OCR requests. Review files:',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-dir',type=Path,default=Path('derived/situation_financiere/experiment_ocr_v3'))
    p.add_argument('--repeated',default='repeated_name_matching')
    p.add_argument('--longitudinal',default='longitudinal_matching_recovered_pages')
    p.add_argument('--ordered',default='ordered_matching_recovered_pages')
    p.add_argument('--output',type=Path)
    p.add_argument('--allow-incomplete-diagnostics',action='store_true',help='For offline snapshots only; do not treat absent diagnostics as zero')
    run(p.parse_args())


if __name__=='__main__':
    main()
