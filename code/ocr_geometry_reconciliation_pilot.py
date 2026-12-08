#!/usr/bin/env python3
"""Audit existing OCR against independent V3 row geometry; no OCR requests.

Run from the repository root:
  .venv/bin/python code/ocr_geometry_reconciliation_pilot.py --year 1878 1882 1884
Requires ocr_structure_pilot_v2.py alongside this script. Does not change caches,
geometry or production outputs. Counts and exact cross-pass links are proposals,
not verified commune identities, row coordinates or tax allocations.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import re
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from ocr_structure_pilot_v2 import audit, CORE, META

PANEL = re.compile(r'^(p(\d{4})_(left|right|single)_(col[12]))_(\d+)dpi$')
NUMERIC = CORE[1:]
FILES = {
    'municipal_candidates.csv': [*META, 'source_row_id', *CORE,
                                 'revenus_bureau_bienfaisance_raw', 'core_status'],
    'extraordinary_tax_candidates.csv': [*META, 'source_row_id', 'parent_source_row_id',
        'suggested_parent_source_row_id', 'association_status', 'entry_number',
        'line_index', 'centimes_raw', 'expiry_raw', 'pair_status', 'amount_parts_json',
        'expiry_parts_json'],
    'row_audit.csv': [*META, 'source_row_id', 'row_type', 'parent_source_row_id',
                     'suggested_parent_source_row_id', 'cells_json'],
    'panel_summary.csv': ['panel_key', 'variant', 'municipal_anchors', 'distinct_raw_names',
                          'rowspan_tax_continuations', 'explicit_tax_only',
                          'unnamed_core_or_subtotal', 'other_rows', 'issues'],
}


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


from ocr_common import read_csv as load_csv


from ocr_common import write_csv as save_csv


def keyed(rows, field):
    out = {}
    for r in rows:
        key = r[field]
        if key in out:
            raise ValueError(f'Duplicate {field}: {key}')
        out[key] = r
    return out


def as_int(value):
    return int(value or 0)


def exact_core(row):
    """Strict within-panel numeric key. Thousands separators in integer fields;
    comma or dot decimal separator in centime value. Reject malformed values.
    No fuzzy matching or substitutions of OCR errors.
    """
    result = []
    for i, key in enumerate(NUMERIC):
        s = str(row.get(key, '')).strip().replace('\u00a0', ' ').replace('\u202f', ' ')
        if i == 3:
            if not re.fullmatch(r'\d+(?:[,.]\d{1,2})?', s):
                return None
            try:
                result.append(str(Decimal(s.replace(',', '.')).normalize()))
            except InvalidOperation:
                return None
        else:
            if not re.fullmatch(r'(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,3}(?: \d{3})+)', s):
                return None
            result.append(str(int(s.replace(',', '').replace(' ', ''))))
    return tuple(result)


def parse_cache(path, variant, spec, image_hash):
    if not path.is_file():
        return 'missing_cache', {}, ''
    if not image_hash:
        return 'missing_geometry_source_hash', {}, ''
    try:
        doc = load_json(path)
        found = (int(doc['year']), int(doc['pdf_page']), doc['side'], doc['panel'])
        if found != spec:
            return 'cache_metadata_mismatch', {}, str(found)
        # A masked image is different from the original, so compare its recorded
        # parent hash; this does not verify the masked pixel content itself.
        hash_field = 'image_sha256' if variant == 'baseline' else 'original_image_sha256'
        if doc.get(hash_field) != image_hash:
            return 'cache_source_hash_mismatch', {}, ''
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            with contextlib.redirect_stdout(io.StringIO()):
                audit([path], temp, variant)
            result = {name: load_csv(temp / name) for name in FILES}
        return 'parsed', result, ''
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
        return 'parse_error', {}, f'{type(e).__name__}: {e}'


def cross_pass_links(base, mask):
    """Match unique exact five-value keys within a panel only. Never transfer
    by row ordinal alone. Inconsistent relative order is flagged globally.
    """
    indexes = []
    for rows in (base, mask):
        keys = defaultdict(list)
        for rank, row in enumerate(rows, 1):
            key = exact_core(row)
            if key is not None:
                keys[key].append((rank, row))
        indexes.append(keys)
    a, b = indexes
    pairs = [(a[k][0], b[k][0], k) for k in a.keys() & b.keys()
             if len(a[k]) == len(b[k]) == 1]
    pairs.sort(key=lambda t: t[0][0])
    ranks = [t[1][0] for t in pairs]
    order_ok = ranks == sorted(ranks)
    links = []
    for (ar, aa), (br, bb), key in pairs:
        links.append({'baseline_source_row_id': aa['source_row_id'],
                      'masked_source_row_id': bb['source_row_id'],
                      'baseline_rank': ar, 'masked_rank': br,
                      'core_key': '|'.join(key),
                      'baseline_name': aa['commune_raw'], 'masked_name': bb['commune_raw'],
                      'status': 'unique_exact_core_proposal' if order_ok else 'order_conflict_review'})
    return links, order_ok


def run(root, year, *, exp=None, masked_cache=None, exclude_core_only=False):
    base = root / 'derived/situation_financiere'
    exp = Path(exp) if exp is not None else base / 'experiment_ocr_v3'
    masked_cache = Path(masked_cache) if masked_cache is not None else exp / 'masked_cache'
    cols = keyed(load_json(exp / 'column_geometry_v2' / str(year) / 'column_geometry.json'), 'panel')
    rowdir = exp / 'row_geometry_v3' / str(year)
    summaries = keyed(load_csv(rowdir / 'panel_summary.csv'), 'panel')
    rowmeta = keyed(load_json(rowdir / 'row_geometry.json'), 'panel')
    if set(cols) != set(summaries):
        raise ValueError(f'{year}: column and row panel sets disagree')
    out = exp / 'geometry_ocr_audit' / str(year)
    merged = {v: {name: [] for name in FILES} for v in ('baseline', 'masked')}
    audit_rows, links_all, taxlinks = [], [], []
    for panel, geom in sorted(cols.items()):
        m = PANEL.fullmatch(panel)
        if not m:
            raise ValueError(f'Unexpected panel identifier: {panel}')
        prefix, p, side, col, _ = m.groups()
        spec = (year, int(p), side, col)
        row = summaries[panel]
        image_hash = geom.get('image_sha256')
        meta = rowmeta.get(panel)
        geometry_hash_ok = bool(meta and image_hash and meta.get('image_sha256') == image_hash)
        flags = []
        n = as_int(row['municipal_anchor_proposals'])
        if row['status'] != 'review_proposed_rows' or not geometry_hash_ok:
            flags.append('geometry_unresolved_or_unverified')
        if as_int(row['outside_support_rule_bands']):
            flags.append('printed_rules_outside_geometry_support')
        if as_int(row['missing_core_column_support']):
            flags.append('partial_core_column_support')
        if as_int(row['uncertain_rows']):
            flags.append('uncertain_geometry_rows')
        results = {}
        paths = {'baseline': base / 'ocr/mistral/segmented' / str(year) / f'{prefix}.json',
                 'masked': masked_cache / f'{year}_{prefix}.json'}
        for variant, path in paths.items():
            # Targeted core-only caches belong exclusively to the late
            # secondary stage. Do not feed them into the reference-building pass.
            if (exclude_core_only and variant == 'masked' and path.is_file()
                    and load_json(path).get('mask_scope') == 'core_only'):
                status, data, error = 'missing_cache', {}, ''
            else:
                status, data, error = parse_cache(path, variant, spec, image_hash)
            results[variant] = (status, data, error)
            if status == 'parsed':
                for name, items in data.items():
                    merged[variant][name].extend(items)
        bs, bd, be = results['baseline']
        ms, md, me = results['masked']
        a = bd.get('municipal_candidates.csv', [])
        b = md.get('municipal_candidates.csv', [])
        tax = bd.get('extraordinary_tax_candidates.csv', [])
        original_summary = bd.get('panel_summary.csv', [{}])[0]
        if bs != 'parsed':
            flags.append('baseline_' + bs)
        elif not a:
            flags.append('baseline_no_municipal_rows')
        if bs == 'parsed' and geometry_hash_ok and n != len(a):
            flags.append('baseline_geometry_count_mismatch')
        if ms == 'parsed' and geometry_hash_ok and n != len(b):
            flags.append('masked_geometry_count_mismatch')
        if ms not in ('parsed', 'missing_cache'):
            flags.append('masked_' + ms)
        if bs == 'parsed' and len({r['commune_raw'] for r in a}) < len(a):
            flags.append('baseline_repeated_raw_names')
        if bs == 'parsed' and any(t['pair_status'] != 'numeric_pair_unverified' or not t['parent_source_row_id'] for t in tax):
            flags.append('tax_entries_need_review')
        links, order_ok = cross_pass_links(a, b)
        if not order_ok:
            flags.append('cross_pass_order_conflict')
        if ms == 'parsed' and bs == 'parsed' and len(links) != max(len(a), len(b)):
            flags.append('cross_pass_unmatched_rows')
        for link in links:
            links_all.append({'panel': panel, **link})
        good_links = {r['baseline_source_row_id']: r['masked_source_row_id']
                      for r in links if r['status'] == 'unique_exact_core_proposal'}
        for t in tax:
            parent = t['parent_source_row_id']
            proposed = good_links.get(parent, '')
            taxlinks.append({'panel': panel, 'tax_source_row_id': t['source_row_id'],
                             'entry_number': t['entry_number'], 'centimes_raw': t['centimes_raw'],
                             'expiry_raw': t['expiry_raw'], 'baseline_parent': parent,
                             'baseline_association_status': t['association_status'],
                             'pair_status': t['pair_status'], 'masked_parent_proposal': proposed,
                             'status': 'cross_pass_parent_proposal_unverified' if proposed else 'unresolved_cross_pass_parent'})
        if bs != 'parsed' or not a:
            action = 'review_cache_or_reextract'
        elif not geometry_hash_ok or row['status'] != 'review_proposed_rows' or any(as_int(row[k]) for k in ('outside_support_rule_bands', 'missing_core_column_support')):
            action = 'review_geometry_coverage'
        elif len(a) != n:
            action = 'compare_ocr_and_geometry_rows'
        elif 'baseline_repeated_raw_names' in flags:
            action = 'review_identity_or_ocr'
        else:
            action = 'count_agreement_only'
        audit_rows.append(dict(year=year, panel=panel, geometry_status=row['status'],
            geometry_hash_ok=geometry_hash_ok, geometry_rows=n, partial_core_rows=as_int(row['missing_core_column_support']),
            possible_subtotals=as_int(row['possible_subtotals_or_incomplete']),
            outside_support_bands=as_int(row['outside_support_rule_bands']),
            baseline_status=bs, baseline_rows=len(a) if bs=='parsed' else '',
            baseline_minus_geometry=len(a)-n if bs=='parsed' and geometry_hash_ok else '',
            baseline_rowspan_continuations=original_summary.get('rowspan_tax_continuations',''),
            baseline_explicit_tax_only=original_summary.get('explicit_tax_only',''),
            baseline_tax_records=len(tax) if bs=='parsed' else '',
            baseline_unassigned_tax_records=sum(not t['parent_source_row_id'] for t in tax) if bs=='parsed' else '',
            masked_status=ms, masked_rows=len(b) if ms=='parsed' else '',
            unique_cross_pass_links=len(links) if bs==ms=='parsed' else '',
            proposed_tax_cross_pass_links=sum(bool(good_links.get(t['parent_source_row_id'])) for t in tax) if bs==ms=='parsed' else '',
            action=action, flags=';'.join(flags), baseline_parser_issues=original_summary.get('issues',''),
            baseline_error=be, masked_error=me))
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out/'panel_audit.csv', audit_rows, list(audit_rows[0]))
    save_csv(out/'cross_pass_links.csv', links_all, ['panel','baseline_source_row_id','masked_source_row_id','baseline_rank','masked_rank','core_key','baseline_name','masked_name','status'])
    save_csv(out/'tax_parent_proposals.csv', taxlinks, ['panel','tax_source_row_id','entry_number','centimes_raw','expiry_raw','baseline_parent','baseline_association_status','pair_status','masked_parent_proposal','status'])
    for variant, datasets in merged.items():
        for name, rows in datasets.items():
            save_csv(out/variant/name, rows, FILES[name])
    print(f'{year}: {len(audit_rows)} panels | baseline parsed: {sum(r["baseline_status"]=="parsed" for r in audit_rows)} | masked parsed: {sum(r["masked_status"]=="parsed" for r in audit_rows)}')
    for k,v in sorted(Counter(r['action'] for r in audit_rows).items()):
        print(f'  {k}: {v}')
    print(f'  {len(links_all)} exact cross-pass proposals; no OCR requests. {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--year', type=int, nargs='+', required=True)
    args = parser.parse_args()
    for year in dict.fromkeys(args.year):
        run(args.root.resolve(), year)


if __name__ == '__main__':
    main()
