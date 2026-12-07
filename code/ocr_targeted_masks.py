#!/usr/bin/env python3
"""Prepare review-only, core-column OCR masks from frozen geometry.

Uses explicitly selected panel IDs or the largest positive geometry count
gaps from the existing review queue. Does not call OCR, change an original
image/cache, or modify any panel/matching data.
The right-hand fiscal detail is suppressed for this alternate OCR pass only.
Clamped endpoints outside fitted support are proposals requiring visual review.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path('derived/situation_financiere')
EXP = BASE / 'experiment_ocr_v3'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_records(path):
    rows = load_json(path)
    result = {r['panel']: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate panel records in {path}')
    return result


def save_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Cannot write {path}')


def prepare_panel(source, geometry, row_geometry, key, output, margin):
    sha = digest(source)
    if sha != geometry.get('image_sha256') or sha != row_geometry.get('image_sha256'):
        raise ValueError(f'{key}: original image does not match both geometry manifests')
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'{key}: cannot decode image')
    h, w = image.shape[:2]
    if (h, w) != (geometry.get('height'), geometry.get('width')):
        raise ValueError(f'{key}: image dimensions differ from frozen geometry')
    if geometry.get('status') not in ('review_proposed_geometry', 'partial_rule_trace'):
        raise ValueError(f'{key}: no acceptable geometry proposal')
    paths = geometry.get('paths', {})
    if not all(paths.get(k) for k in ('total_centimes_left', 'extraordinary_left')):
        raise ValueError(f'{key}: missing boundary on one side of total centimes')
    if row_geometry.get('header_method') != 'paired_horizontal_rules':
        raise ValueError(f'{key}: header requires manual review')
    header = float(row_geometry['header_y_fraction'])
    if not 0 < header < .5:
        raise ValueError(f'{key}: implausible header')
    body = int(np.ceil(h * header)) + 2
    y = np.arange(body, h)
    u = 2 * (y + .5) / h - 1
    def positions(label):
        p = paths[label]
        lo, hi = map(float, p['active_y_range'])
        c = np.asarray(p['coefficients'], dtype=float)
        if not (-1 <= lo < hi <= 1 and 1 <= len(c) <= 3 and np.isfinite(c).all()):
            raise ValueError(f'{key}: malformed {label} path')
        # Do not polynomial-extrapolate: hold the endpoint outside fitted support.
        return np.polyval(c, np.clip(u, lo, hi)), (u >= lo) & (u <= hi)
    left, left_support = positions('total_centimes_left')
    right, right_support = positions('extraordinary_left')
    if not (np.isfinite(left).all() and np.isfinite(right).all()
            and np.all((right-left) > .018) and np.all(right > .4)
            and np.all(right + margin < .98)):
        raise ValueError(f'{key}: unsafe core boundary')
    cut = np.ceil((right + margin)*w).astype(int)
    masked = image.copy()
    for yy, xx in zip(y, cut):
        masked[yy, xx:] = 255
    overlay = image.copy()
    points = np.column_stack((cut, y)).astype(np.int32)
    # Red marks the actual proposed cut, orange marks unsupported endpoint holds.
    cv2.polylines(overlay, [points], False, (0, 0, 255), max(2, round(w*.002)))
    unsupported = ~(left_support & right_support)
    for first, last in np.flatnonzero(np.diff(np.r_[False, unsupported, False])).reshape(-1, 2):
        if last-first > 1:
            cv2.polylines(overlay, [points[first:last]], False, (0, 150, 255), max(2, round(w*.003)))
    mask_path = output / f'{key}_masked.png'
    review_path = output / f'{key}_review.png'
    save_png(mask_path, masked)
    save_png(review_path, overlay)
    return {'panel_id': key, 'status': 'needs_visual_review', 'source_image': str(source),
            'source_sha256': sha, 'masked_image': mask_path.name,
            'masked_sha256': digest(mask_path), 'review_image': review_path.name,
            'header_y_fraction': header, 'right_margin_fraction': margin,
            'body_fraction_outside_joint_boundary_support': float(unsupported.mean()),
            'boundary': paths['extraordinary_left'],
            'note': 'Header unchanged. All body cells right of total centimes withheld; endpoint holds must be reviewed. No source pixels changed.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument('--panel', nargs='+', help='Exact panel IDs from review queue')
    selection.add_argument('--top-gaps', type=int, metavar='N',
                           help='Prepare at most N panels with the largest positive geometry count gaps and no cached masked pass')
    p.add_argument('--margin', type=float, default=.006, help='Right-side safety margin as fraction of image width')
    args = p.parse_args()
    if not 0 <= args.margin <= .02:
        p.error('Margin must be between 0 and .02')
    root = args.root.resolve()
    exp = root / EXP
    queue = exp / 'targeted_review/panel_review_queue.csv'
    with queue.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    by_id = {r['panel_id']: r for r in rows}
    if len(rows) != len(by_id):
        p.error('Duplicate panel IDs in review queue')
    if args.top_gaps is not None:
        if args.top_gaps < 1:
            p.error('--top-gaps must be positive')
        eligible = []
        for r in rows:
            gap = int(r['positive_geometry_count_gap'] or 0)
            if gap <= 0 or r.get('masked_rows', '').strip():
                continue
            if r.get('geometry_fully_supported', '').strip().lower() not in ('true', '1'):
                continue
            if (exp / 'masked_cache' / f"{r['panel_id']}.json").exists():
                continue
            eligible.append((gap, r['panel_id']))
        eligible.sort(key=lambda item: (-item[0], item[1]))
        keys = [key for _, key in eligible[:args.top_gaps]]
        if not keys:
            print('No uncached panels with positive supported geometry gaps. No OCR requests.')
            return
        print('Automatically selected:', ', '.join(keys))
    else:
        keys = list(dict.fromkeys(args.panel))
    if any(k not in by_id for k in keys):
        p.error('Unknown panel ID(s): ' + ', '.join(k for k in keys if k not in by_id))
    output = exp / 'targeted_masks'
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for key in keys:
        rec = by_id[key]
        try:
            sources = json.loads(rec['source_images'])
            year = int(rec['year'])
            allowed = (root / BASE / 'table_panels' / str(year) / 'accepted').resolve()
            # Some empty OCR panels have no matched source-image links in the queue.
            # Locate the accepted image by exact panel identity, then verify its hash.
            prefix = f'p{int(rec["pdf_page"]):04d}_{rec["side"]}_{rec["panel"]}'
            candidates = sorted(allowed.glob(f'{prefix}_*dpi.png'))
            if len(candidates) != 1:
                raise ValueError(f'Expected exactly one accepted image for {prefix}; found {len(candidates)}')
            source = candidates[0].resolve()
            if source.parent != allowed or (sources and source not in {(root / s).resolve() for s in sources}):
                raise ValueError('Accepted image disagrees with review queue source')
            g = read_records(exp / 'column_geometry_v2' / str(year) / 'column_geometry.json')[source.stem]
            r = read_records(exp / 'row_geometry_v3' / str(year) / 'row_geometry.json')[source.stem]
            result = prepare_panel(source, g, r, key, output, args.margin)
        except (OSError, KeyError, ValueError, TypeError, cv2.error) as error:
            result = {'panel_id': key, 'status': 'blocked', 'error': str(error)}
        manifest.append(result)
        print(key, result['status'], result.get('error', ''))
    (output / 'mask_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(f'{sum(r["status"] == "needs_visual_review" for r in manifest)} / {len(keys)} masks prepared; 0 OCR requests. Review actual masks before use.')
    print(output)


if __name__ == '__main__':
    main()
