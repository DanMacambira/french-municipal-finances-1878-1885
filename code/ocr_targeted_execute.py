#!/usr/bin/env python3
"""Submit only visually approved targeted masks; cache each response separately.

Dry run unless --execute is supplied. Run from repository root with the existing
situation_financiere.api_ocr helper. The manifest is the batch selection; no
fixed years or panel IDs. Never overwrites primary or secondary caches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('derived/situation_financiere')
EXP = BASE / 'experiment_ocr_v3'
KEY = re.compile(r'(\d{4})_(p(\d{4})_(left|right|single)_(col[12]))\Z')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def valid_response(response):
    return (isinstance(response, dict) and isinstance(response.get('pages'), list)
            and bool(response['pages']) and all(isinstance(p, dict) for p in response['pages']))


def spec(doc):
    return int(doc['year']), int(doc['pdf_page']), doc['side'], doc['panel']


def existing(task):
    path = task['target']
    if not path.exists():
        return False
    data = read_json(path)
    if (spec(data) != task['spec'] or data.get('model') != task['model']
            or data.get('original_image_sha256') != task['record']['source_sha256']
            or data.get('image_sha256') != task['record']['masked_sha256']
            or not valid_response(data.get('response'))):
        raise ValueError(f'Existing secondary cache differs or is invalid; refusing overwrite: {path}')
    return True


def verify_images(task):
    for path, key in ((task['source'], 'source_sha256'), (task['image'], 'masked_sha256')):
        if digest(path) != task['record'][key]:
            raise ValueError(f'Image changed since mask preparation: {path}')


def plan(root, directory=None):
    exp = (root / EXP).resolve()
    directory = (Path(directory) if directory is not None else exp / 'targeted_masks').resolve()
    if exp not in directory.parents:
        raise ValueError('Mask directory must be inside the experiment directory')
    records = read_json(directory / 'mask_manifest.json')
    if not isinstance(records, list) or not records:
        raise ValueError('Empty or invalid mask manifest')
    tasks, seen = [], set()
    for record in records:
        key = record['panel_id']
        m = KEY.fullmatch(key)
        if not m or key in seen:
            raise ValueError(f'Invalid or duplicate panel ID: {key}')
        seen.add(key)
        if record['status'] != 'needs_visual_review':
            raise ValueError(f'{key}: mask not ready; resolve blocked records before execution')
        y, prefix, page, side, col = m.groups()
        identity = int(y), int(page), side, col
        source = (root / record['source_image']).resolve()
        allowed = (root / BASE / 'table_panels' / y / 'accepted').resolve()
        if source.parent != allowed or not re.fullmatch(re.escape(prefix)+r'_\d+dpi\.png', source.name):
            raise ValueError(f'{key}: source is not the expected accepted panel')
        image = (directory / record['masked_image']).resolve()
        if image.parent != directory or image.name != f'{key}_masked.png':
            raise ValueError(f'{key}: unexpected mask filename')
        baseline = root / BASE / 'ocr/mistral/segmented' / y / f'{prefix}.json'
        primary = read_json(baseline)
        if (spec(primary) != identity or primary.get('image_sha256') != record['source_sha256']
                or not primary.get('model') or not primary.get('source_pdf')
                or not valid_response(primary.get('response'))):
            raise ValueError(f'{key}: primary cache metadata mismatch: {baseline}')
        target = exp / 'masked_cache' / f'{key}.json'
        task = dict(key=key, spec=identity, source=source, image=image, record=record,
                    primary=primary, model=primary['model'], target=target)
        verify_images(task)
        task['cached'] = existing(task)
        tasks.append(task)
    return tasks


def create_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.link(name, path)  # Atomic, fails if another file already exists.
    finally:
        Path(name).unlink(missing_ok=True)


def run(root, execute, limit, directory=None):
    tasks = plan(root, directory)
    pending = [t for t in tasks if not t['cached']]
    for t in tasks:
        print(t['key'], t['model'], 'cache hit' if t['cached'] else 'pending')
    print(f'{len(pending)} new panel submissions planned; limit {limit}.', flush=True)
    if len(pending) > limit:
        raise ValueError('Batch exceeds --max-requests; no calls made')
    if not execute or not pending:
        print('No OCR requests made.')
        return
    if not os.environ.get('MISTRAL_API_KEY', '').strip():
        raise RuntimeError('Set MISTRAL_API_KEY in this shell before executing.')
    from situation_financiere import api_ocr
    for t in pending:
        if existing(t):
            continue
        verify_images(t)
        print(f'OCR {t["key"]} ({t["model"]})', flush=True)
        response = api_ocr(t['image'], t['model'])
        if not valid_response(response):
            raise ValueError(f'{t["key"]}: invalid response; no cache written')
        y, page, side, col = t['spec']
        data = dict(year=y, pdf_page=page, side=side, panel=col,
                    source_pdf=t['primary']['source_pdf'],
                    segmentation_source='experiment_masked_core_columns',
                    model=t['model'], image=str(t['image'].relative_to(root)),
                    image_sha256=t['record']['masked_sha256'],
                    original_image_sha256=t['record']['source_sha256'],
                    mask_scope='core_only', visual_approval='explicit_execute_after_review',
                    mask_manifest_record=t['record'],
                    extracted_at_utc=datetime.now(timezone.utc).isoformat(), response=response)
        create_json(t['target'], data)
        print(f'Saved {t["target"]}', flush=True)
    print('Targeted OCR complete. No existing caches overwritten.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--mask-dir', type=Path, help='Use a separate prepared mask batch directory')
    p.add_argument('--execute', action='store_true', help='Authorize paid OCR after visual approval of all manifest masks')
    p.add_argument('--max-requests', type=int, default=3, help='Maximum new panel submissions in this run')
    args = p.parse_args()
    if args.max_requests < 0:
        p.error('--max-requests must be nonnegative')
    run(args.root.resolve(), args.execute, args.max_requests, args.mask_dir)


if __name__ == '__main__':
    main()
