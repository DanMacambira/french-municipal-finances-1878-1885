#!/usr/bin/env python3
"""Import TRF-GIS historical geographical identifiers and audit BNF coverage.

Victor Gay (2021) is used only for the annual geographical mapping. No census
or interpolated population variables are read, no fiscal values are imported,
and no existing BNF observations or OCR caches are modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIR = ROOT.parent / 'shared_data' / 'commune_canton_maps'
OUTPUT_DIR = ROOT / 'derived/situation_financiere/experiment_ocr_v3/historical_mapping'
YEARS = tuple(range(1878, 1886))
SOURCE_COLUMNS = [
    'cassini', 'insee', 'com_name', 'com_name_prop', 'dep', 'dep_name_prop',
    'depar', 'ar_name_prop', 'deppct', 'pct_name', 'pct_name_prop', 'pct_type',
]
KEY = ['year', 'cassini_id']
CORE = ['population', 'superficie_hectares', 'revenus_annuels_francs',
        'valeur_centime_francs', 'centimes_total']


def as_integer(series, name):
    numbers = pd.to_numeric(series, errors='coerce')
    if numbers.isna().any() or (numbers % 1 != 0).any():
        raise ValueError(f'Missing or non-integer value in {name}')
    return numbers.astype('int64')


def read_year(directory, year, department):
    stem = f'COG_COMMUNES_{year}'
    dta, txt = directory / (stem + '.dta'), directory / (stem + '.txt')
    if dta.is_file():
        source = dta
        data = pd.read_stata(source, columns=SOURCE_COLUMNS,
                             convert_categoricals=False)
    elif txt.is_file():
        source = txt
        for encoding in ('utf-8-sig', 'cp1252', 'latin-1'):
            try:
                data = pd.read_csv(source, usecols=SOURCE_COLUMNS, dtype=str,
                                   keep_default_na=False, encoding=encoding)
                break
            except UnicodeDecodeError:
                if encoding == 'latin-1':
                    raise
    else:
        raise FileNotFoundError(f'Expected {dta} or {txt}')

    data = data.loc[data['dep'].astype(str).str.strip().str.upper().eq(department),
                    SOURCE_COLUMNS].copy()
    if data.empty:
        raise ValueError(f'No records for department {department} in {source}')
    data = data.rename(columns={'cassini': 'cassini_id'})
    data.insert(0, 'year', year)
    data['cassini_id'] = as_integer(data['cassini_id'], 'cassini_id')
    if (data['cassini_id'] <= 0).any() or data.duplicated(KEY).any():
        raise ValueError(f'Nonpositive or duplicate Cassini IDs in {source}')
    data['pct_type'] = as_integer(data['pct_type'], 'pct_type')
    for col in ('insee', 'dep', 'depar', 'deppct'):
        data[col] = data[col].astype('string').str.strip()
    data['source_file'] = source.name
    # Do not use population or present-day commune status to select historical records.
    return data.sort_values(KEY).reset_index(drop=True)


def save(data, directory, name):
    data.to_csv(directory / name, index=False)


def audit_panel(panel_path, roster, directory):
    # Read original BNF values only to check completeness; do not copy them
    # into the geographical reference or replace them using external sources.
    panel = pd.read_csv(panel_path, usecols=KEY + CORE,
                        dtype={'cassini_id': 'string'})
    panel['year'] = as_integer(panel['year'], 'panel year')
    panel['cassini_id'] = as_integer(panel['cassini_id'], 'panel cassini_id')
    panel = panel.loc[panel.year.isin(roster.year.unique())].copy()
    if panel.duplicated(KEY).any():
        raise ValueError('Duplicate commune-year keys in BNF panel')
    panel['core_complete'] = panel[CORE].apply(pd.to_numeric, errors='coerce').notna().all(axis=1)
    joined = roster.merge(panel[KEY + ['core_complete']], on=KEY,
                          how='outer', validate='one_to_one', indicator=True)
    missing = joined.loc[joined['_merge'].eq('left_only'), roster.columns]
    unexpected = joined.loc[joined['_merge'].eq('right_only'), KEY + ['core_complete']]
    matched = joined.loc[joined['_merge'].eq('both')].copy()
    save(missing, directory, 'missing_commune_years.csv')
    save(unexpected, directory, 'unexpected_panel_keys.csv')
    save(matched.drop(columns='_merge'), directory, 'matched_commune_years.csv')
    summary = []
    for y, annual in roster.groupby('year'):
        observed = matched.loc[matched.year.eq(y)]
        n = len(annual)
        n_complete = int(observed['core_complete'].eq(True).sum())
        summary.append(dict(year=y, reference_communes=n,
                            matched_communes=len(observed), missing_communes=n-len(observed),
                            unexpected_keys=int(unexpected.year.eq(y).sum()),
                            complete_core_matched=n_complete,
                            coverage_pct=round(100*len(observed)/n, 4),
                            complete_core_coverage_pct=round(100*n_complete/n, 4)))
    summary = pd.DataFrame(summary)
    save(summary, directory, 'coverage_summary.csv')
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', type=Path, default=REFERENCE_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--department', default='62')
    parser.add_argument('--year', type=int, nargs='+', default=YEARS)
    parser.add_argument('--panel', type=Path, help='Optional BNF panel CSV (read-only)')
    args = parser.parse_args()
    years = sorted(set(args.year))
    department = args.department.strip().upper().zfill(2)
    print(f'Reading geographical mapping from {args.reference_dir.resolve()}')
    data = {y: read_year(args.reference_dir, y, department) for y in years}
    roster = pd.concat([data[y] for y in years], ignore_index=True).sort_values(KEY)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save(roster, args.output_dir, 'commune_year_reference.csv')
    roster_summary = roster.groupby('year').agg(
        reference_communes=('cassini_id', 'size'),
        pseudo_cantons=('deppct', 'nunique'), arrondissements=('depar', 'nunique'),
    ).reset_index()
    save(roster_summary, args.output_dir, 'roster_summary.csv')
    canton_cols = ['year', 'dep', 'depar', 'deppct', 'pct_name', 'pct_name_prop', 'pct_type']
    cantons = roster.groupby(canton_cols, dropna=False).size().rename('communes').reset_index()
    save(cantons, args.output_dir, 'canton_reference.csv')
    if args.panel:
        audit_panel(args.panel, roster, args.output_dir)
    metadata = dict(source='Victor Gay (2021), Mapping the Third Republic, TRF-GIS Communes, CC BY 4.0',
                    department=department, years=years,
                    source_columns=SOURCE_COLUMNS,
                    panel=str(args.panel) if args.panel else None,
                    source_files={y: data[y].source_file.iloc[0] for y in data},
                    use='Geographical mapping and roster comparison only.',
                    roster_rule='Annual departmental nomenclature; reconcile any differences with BNF.',
                    external_population_used=False, modifies_ocr=False, modifies_panel=False)
    (args.output_dir / 'run_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(roster_summary.to_string(index=False))
    print(f'Wrote geographical reference and audit to {args.output_dir}')


if __name__ == '__main__':
    main()
