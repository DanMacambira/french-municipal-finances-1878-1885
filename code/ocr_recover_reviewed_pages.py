#!/usr/bin/env python3
"""Approve hash-pinned, visually reviewed table crops from a department CSV.

Dry run by default. --apply copies only the reviewed, hash-pinned crops and
updates the stage-2 manifests, preserving the original review artifacts.
--execute-ocr is the only mode that calls Mistral. Existing caches are never
replaced. Run from repository root, next to code/situation_financiere.py.
No municipal values or geographic identities are modified by this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re 
import tempfile
from datetime import datetime, timezone
from pathlib import Path

MARKER = 'manual_visual_approval_core:'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_bytes(path, data, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(name, path)
        else:
            # Atomically create only when the destination does not exist.
            os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def csv_bytes(fields, rows):
    import io
    f = io.StringIO(newline='')
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode('utf-8')


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_cache(task):
    path = task['cache']
    if not path.exists():
        return False
    data = read_json(path)
    if (str(data.get('year')) != str(task['year']) or
        str(data.get('pdf_page')) != str(task['page']) or
        data.get('side') != task['side'] or data.get('panel') != task['panel'] or
        data.get('image_sha256') != task['sha256'] or
        not isinstance(data.get('response'), dict) or
        not data['response'].get('pages')):
        raise ValueError(f'Existing cache differs or is incomplete; refusing to overwrite: {path}')
    return True


def read_approvals(path):
    fields, rows = read_csv(path)
    required = {'department', 'year', 'pdf_page', 'printed_side', 'previous_status',
                'approval_reason', 'source_sha256', 'col1_sha256', 'col2_sha256'}
    if not required.issubset(fields) or not rows:
        raise ValueError(f'Approval CSV is empty or missing fields: {path}')
    departments = {r['department'].strip() for r in rows}
    if len(departments) != 1 or not next(iter(departments)):
        raise ValueError('Use one department per approval CSV and repository')
    seen = set()
    for r in rows:
        year, page = int(r['year']), int(r['pdf_page'])
        side = r['printed_side']
        key = (year, page, side)
        if key in seen or not (1000 <= year <= 9999) or page < 1:
            raise ValueError(f'Invalid or duplicate approval key: {key}')
        seen.add(key)
        if side not in {'single', 'left', 'right'}:
            raise ValueError(f'Invalid printed side: {key}')
        if not re.fullmatch(r'accepted_[a-z_]+_pending_review', r['previous_status']):
            raise ValueError(f'Invalid prior status: {key}')
        if not r['approval_reason'].strip():
            raise ValueError(f'Missing approval reason: {key}')
        for field in ('source_sha256', 'col1_sha256', 'col2_sha256'):
            if not re.fullmatch(r'[0-9a-f]{64}', r[field]):
                raise ValueError(f'Invalid {field}: {key}')
    return rows


def plan(root, approvals):
    base = root / 'derived/situation_financiere'
    tables = base / 'table_panels'
    reports = {}
    tasks = []
    for approval in approvals:
        year, page = int(approval['year']), int(approval['pdf_page'])
        side = approval['printed_side']
        pending = approval['previous_status']
        source_hash = approval['source_sha256']
        folder = tables / str(year)
        manifest = folder / 'table_split_review.csv'
        if year not in reports:
            reports[year] = (manifest, *read_csv(manifest))
        _, _, rows = reports[year]
        found = [r for r in rows if int(r['pdf_page']) == page and r['printed_side'] == side]
        if len(found) != 1:
            raise ValueError(f'{year} p{page} {side}: expected exactly one manifest row')
        row = found[0]
        already = row['status'] == 'accepted' and row['reason'].startswith(MARKER)
        if not (row['status'] == pending or already) or row['input_sha256'] != source_hash or row['table_count'] != '2':
            raise ValueError(f'{year} p{page} {side}: reviewed manifest does not match; review again')
        source = folder / 'needs_review' / f'p{page:04d}_{side}_source_200dpi.png'
        if not source.is_file() or digest(source) != source_hash:
            raise ValueError(f'Reviewed source missing or changed: {source}')
        for col in (1, 2):
            expected = approval[f'col{col}_sha256']
            name = f'p{page:04d}_{side}_col{col}_200dpi.png'
            if Path(row[f'table_{col}']).name != name:
                raise ValueError(f'{year} p{page}: unexpected crop name')
            src = folder / 'needs_review' / name
            dst = folder / 'accepted' / name
            if not src.is_file() or digest(src) != expected:
                raise ValueError(f'Reviewed image missing or changed: {src}')
            if dst.exists() and digest(dst) != expected:
                raise ValueError(f'Accepted crop differs; refusing to replace: {dst}')
            if already and not dst.is_file():
                raise ValueError(f'Approved manifest has missing crop: {dst}')
            task = dict(department=approval['department'], year=year, page=page, side=side,
                        panel=f'col{col}', src=src, dst=dst, sha256=expected, row=row,
                        approval_reason=approval['approval_reason'], previous_status=pending,
                        already=already, field=f'table_{col}',
                        cache=base/'ocr/mistral/segmented'/str(year)/(name.removesuffix('_200dpi.png')+'.json'))
            task['cache_hit'] = check_cache(task)
            tasks.append(task)
    return base, reports, tasks


def apply(root, base, reports, tasks):
    for task in tasks:
        if not task['dst'].exists():
            atomic_bytes(task['dst'], task['src'].read_bytes())
        if digest(task['dst']) != task['sha256']:
            raise ValueError(f'Accepted image hash mismatch: {task["dst"]}')
    for task in tasks:
        row = task['row']
        row[task['field']] = str(task['dst'])
        row['status'] = 'accepted'
        if not row['reason'].startswith(MARKER):
            row['reason'] = MARKER + row['reason']
    for _, (path, fields, rows) in reports.items():
        new = csv_bytes(fields, rows)
        if new != path.read_bytes():
            backup = path.with_name('table_split_review.before_manual_approval.csv')
            if not backup.exists():
                atomic_bytes(backup, path.read_bytes())
            atomic_bytes(path, new, replace=True)
    # Use the same annual manifest aggregation convention as split_tables.py.
    fields, rows = [], []
    tables = base / 'table_panels'
    for p in sorted(tables.glob('[0-9][0-9][0-9][0-9]/table_split_review.csv')):
        ff, rr = read_csv(p)
        fields.extend(f for f in ff if f not in fields)
        rows.extend(rr)
    side = {'single':0, 'left':1, 'right':2}
    rows.sort(key=lambda r: (int(r['year']), int(r['pdf_page']), side.get(r['printed_side'],9)))
    atomic_bytes(tables/'all_years_table_split_review.csv', csv_bytes(fields, rows), replace=True)
    audit = [dict(department=t['department'], year=t['year'], pdf_page=t['page'],
                  printed_side=t['side'], panel=t['panel'],
                  previous_status=t['previous_status'], status='accepted',
                  approval_reason=t['approval_reason'], reviewed_sha256=t['sha256'],
                  review_image=str(t['src'].relative_to(root)),
                  accepted_image=str(t['dst'].relative_to(root)), scope='core_columns_only') for t in tasks]
    path = base/'experiment_ocr_v3/manual_page_approvals.csv'
    fields = list(audit[0])
    def key(r):
        return tuple(str(r[k]) for k in ('department','year','pdf_page','printed_side','panel'))
    prior = {}
    if path.exists():
        old_fields, old_rows = read_csv(path)
        if not set(fields).issubset(old_fields):
            raise ValueError(f'Unexpected existing audit schema: {path}')
        fields = old_fields
        prior = {key(r): r for r in old_rows}
    prior.update({key(r): r for r in audit})
    atomic_bytes(path, csv_bytes(fields, list(prior.values())), replace=True)
    print(f'Approved {len(tasks)} crops from {len(tasks)//2} pages. Original review images, previews and backups retained.')
    print('Note: old review contact sheets still reflect the original pending review.')


def ocr_plan(tasks):
    # Select the existing model and PDF name from same-year caches, not a
    # hardcoded or newly selected OCR model. Refuse mixed or missing metadata.
    meta = {}
    for year in sorted({t['year'] for t in tasks if not t['cache_hit']}):
        folder = next(t['cache'].parent for t in tasks if t['year'] == year)
        values = set()
        for path in sorted(folder.glob('p*.json')):
            data = read_json(path)
            if str(data.get('year')) != str(year):
                raise ValueError(f'Wrong year in existing cache: {path}')
            if data.get('model') and data.get('source_pdf'):
                values.add((data['model'], data['source_pdf']))
        if len(values) != 1:
            raise ValueError(f'{year}: expected one model/source PDF pair; found {values!r}')
        meta[year] = next(iter(values))
    return meta


def execute(root, tasks):
    if not all(t['already'] for t in tasks):
        raise ValueError('Run --apply before --execute-ocr')
    meta = ocr_plan(tasks)
    pending = [t for t in tasks if not t['cache_hit']]
    if not pending:
        print('All reviewed panels already have matching caches. No requests.')
        return
    from situation_financiere import api_ocr
    for task in pending:
        model, pdf = meta[task['year']]
        # Recheck cache immediately before a request (resumable after errors).
        if check_cache(task):
            continue
        if digest(task['dst']) != task['sha256']:
            raise ValueError(f'Image changed after review: {task["dst"]}')
        print(f'OCR {task["year"]} p{task["page"]} {task["panel"]} ({model})', flush=True)
        response = api_ocr(task['dst'], model)
        if not isinstance(response, dict) or not response.get('pages'):
            raise ValueError('OCR did not return a valid response; cache not written')
        data = dict(year=task['year'], pdf_page=task['page'], side=task['side'], panel=task['panel'],
                    segmentation_source='segmented', source_pdf=pdf, image=str(task['dst'].relative_to(root)),
                    image_sha256=task['sha256'], model=model,
                    extracted_at_utc=datetime.now(timezone.utc).isoformat(), response=response,
                    manual_review_approval='core_columns_only')
        atomic_bytes(task['cache'], (json.dumps(data, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    print('Reviewed-page OCR complete. No pre-existing cache replaced.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--approvals', type=Path, required=True, help='Department approval CSV (relative to repository root, or absolute)')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--apply', action='store_true', help='Approve reviewed crops; no paid OCR')
    group.add_argument('--execute-ocr', action='store_true', help='Paid OCR of missing approved caches only')
    args = p.parse_args()
    root = args.root.resolve()
    approval_path = root / args.approvals
    base, reports, tasks = plan(root, read_approvals(approval_path))
    for task in tasks:
        print(task['year'], f'p{task["page"]:04d}', task['side'], task['panel'],
              'approved' if task['already'] else 'ready_to_approve',
              'cache_hit' if task['cache_hit'] else 'cache_missing')
    print(f'{len(tasks)} hash-verified crops; {sum(not t["cache_hit"] for t in tasks)} panels without matching OCR caches.')
    if args.apply:
        apply(root, base, reports, tasks)
    elif args.execute_ocr:
        execute(root, tasks)
    else:
        print('DRY RUN ONLY. --apply approves crops; --execute-ocr separately authorizes paid requests.')


if __name__ == '__main__':
    main()
