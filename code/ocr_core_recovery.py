#!/usr/bin/env python3
"""Conservative offline recovery of core fields rejected for nonstandard HTML width.

Reads reconciliation audit CSVs (directory or ZIP). Writes new review-only outputs;
never alters original caches, geometry, production data or tax-parent assignments.
Rows are proposals, not validated transcriptions or Cassini assignments.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

CORE = ('commune_raw', 'population_raw', 'superficie_hectares_raw',
        'revenus_annuels_francs_raw', 'valeur_centime_francs_raw', 'centimes_total_raw')
META = ('year', 'pdf_page', 'side', 'panel', 'source_pdf', 'source_image', 'model',
        'variant', 'ocr_page', 'table_id', 'html_row', 'source_row_id')
INTEGER = re.compile(r'(?:\d+|\d{1,3}(?:,\s*\d{3})+|\d{1,3}(?: \d{3})+)\Z')
DECIMAL = re.compile(r'\d+(?:[,.]\s*\d{1,2})?\Z')
HEADING = re.compile(r'\b(TOTAL|TOTAUX|REPORT|REPORTER|CANTON|ARRONDISSEMENT|COMMUNES|POPULATION|NOMS)\b', re.I)
FIELDS = [*META, *CORE, 'html_width', 'core_status', 'unmapped_trailing_cells_json', 'cells_json']


def proposal(row):
    """Require six fresh distinct source cells and five syntactically valid numbers.

    This is not a claim that the first six cells are correctly transcribed or
    aligned. Do not recover an inherited row or an ambiguous fiscal tail here.
    """
    if row['variant'] != 'baseline' or row['row_type'] != 'unexpected_width':
        return None
    cells = json.loads(row['cells_json'])
    if len(cells) not in (7, 8, 10):
        return None
    i = int(row['html_row'])
    if any(not c or c['row'] != i or c['col'] != j or c['colspan'] != 1
           for j, c in enumerate(cells[:6])):
        return None
    vals = [' '.join(c['parts']).strip() for c in cells[:6]]
    if not re.search(r'[^\W\d_]', vals[0]) or HEADING.search(vals[0]):
        return None
    if not all((DECIMAL if j == 4 else INTEGER).fullmatch(vals[j])
               for j in range(1, 6)):
        return None
    return {**{k: row[k] for k in META}, **dict(zip(CORE, vals)),
            'html_width': len(cells), 'core_status': 'nonstandard_width_unverified_proposal',
            'unmapped_trailing_cells_json': json.dumps(cells[6:], ensure_ascii=False),
            'cells_json': row['cells_json']}


def panel_key(row):
    return (int(row['year']), int(row['pdf_page']), row['side'], row['panel'])


def manifest_key(row):
    m = re.fullmatch(r'p(\d+)_(left|right|single)_(col[12])_\d+dpi', row['panel'])
    if not m:
        raise ValueError(f'Unexpected panel name: {row["panel"]}')
    return (int(row['year']), int(m[1]), m[2], m[3])


def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(source, output, years):
    with ExitStack() as stack:
        if source.is_file():
            archive = stack.enter_context(zipfile.ZipFile(source))
            def read(name):
                return list(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'))))
        else:
            def read(name):
                with (source / name).open(encoding='utf-8-sig', newline='') as f:
                    return list(csv.DictReader(f))
        all_proposals, all_panels = [], []
        for year in dict.fromkeys(years):
            raw = read(f'{year}/baseline/row_audit.csv')
            baselines = read(f'{year}/baseline/municipal_candidates.csv')
            manifest = read(f'{year}/panel_audit.csv')
            seen = {r['source_row_id'] for r in baselines}
            recovered = []
            for row in raw:
                rec = proposal(row)
                if rec is None:
                    continue
                if rec['source_row_id'] in seen:
                    raise ValueError(f'Duplicate source row: {rec["source_row_id"]}')
                seen.add(rec['source_row_id'])
                recovered.append(rec)
            counts = Counter(panel_key(r) for r in recovered)
            base_counts = Counter(panel_key(r) for r in baselines)
            rejected_by_panel = defaultdict(Counter)
            for r in raw:
                if r['row_type'] == 'unexpected_width':
                    rejected_by_panel[panel_key(r)][len(json.loads(r['cells_json']))] += 1
            summaries = []
            for row in manifest:
                key = manifest_key(row)
                if row['baseline_status'] == 'parsed' and int(row['baseline_rows']) != base_counts[key]:
                    raise ValueError(f'Baseline row count mismatch: {key}')
                n = counts[key]
                baseline = base_counts[key]
                status = ('recovered_core_proposals' if n else 'no_core_recovery')
                if not baseline and not n:
                    status = 'no_municipal_proposals_review_cache'
                summaries.append({'year': year, 'panel': row['panel'],
                                  'geometry_status': row['geometry_status'], 'geometry_rows': row['geometry_rows'],
                                  'baseline_status': row['baseline_status'], 'baseline_rows': baseline,
                                  'recovered_core_proposals': n, 'combined_core_proposals': baseline+n,
                                  'unexpected_width_counts_json': json.dumps(rejected_by_panel[key], sort_keys=True),
                                  'status': status})
            if sum(counts.values()) != sum(r['recovered_core_proposals'] for r in summaries):
                raise ValueError(f'{year}: recovery proposals outside panel manifest')
            write(output/str(year)/'recovered_core_candidates.csv', FIELDS, recovered)
            write(output/str(year)/'panel_summary.csv', list(summaries[0]), summaries)
            all_proposals.extend(recovered)
            all_panels.extend(summaries)
            print(f'{year}: {len(baselines)} baseline + {len(recovered)} recovery proposals; '
                  f'{sum(r["status"] == "no_municipal_proposals_review_cache" for r in summaries)} panels still empty')
        write(output/'recovered_core_candidates.csv', FIELDS, all_proposals)
        write(output/'panel_summary.csv', list(all_panels[0]), all_panels)
        print(f'Total: {len(all_proposals)} recovery proposals. No OCR requests. {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('derived/situation_financiere/experiment_ocr_v3/geometry_ocr_audit'))
    parser.add_argument('--output', type=Path, default=Path('derived/situation_financiere/experiment_ocr_v3/core_recovery'))
    parser.add_argument('--year', type=int, nargs='+', required=True)
    args = parser.parse_args()
    run(args.input, args.output, args.year)


if __name__ == '__main__':
    main()
