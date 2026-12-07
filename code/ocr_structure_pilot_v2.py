#!/usr/bin/env python3
"""Isolated three-panel OCR experiment; never writes production inputs or caches.

Install alongside code/situation_financiere.py. Run from repository root.
Audit does not require network or OpenCV. Prepare uses OpenCV. Paid OCR is
opt-in and reuses the repository's existing api_ocr function.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

PILOT = [(1882, 247, 'right', 'col1'), (1882, 249, 'right', 'col1'),
         (1880, 272, 'right', 'col1')]
CORE = ('commune_raw', 'population_raw', 'superficie_hectares_raw',
        'revenus_annuels_francs_raw', 'valeur_centime_francs_raw', 'centimes_total_raw')
META = ('year', 'pdf_page', 'side', 'panel', 'source_pdf', 'source_image', 'model',
        'variant', 'ocr_page', 'table_id', 'html_row')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def stem(spec):
    y, p, s, c = spec
    return f'{y}_p{p:04d}_{s}_{c}'


def default_caches(root):
    base = root / 'derived/situation_financiere/ocr/mistral/segmented'
    return [base / str(y) / f'p{p:04d}_{s}_{c}.json' for y,p,s,c in PILOT]


@dataclass(frozen=True)
class Cell:
    origin_row: int
    origin_col: int
    parts: tuple[str, ...]
    rowspan: int
    colspan: int
    tag: str

    @property
    def text(self):
        return ' '.join(x for x in self.parts if x)


def cell_parts(node):
    # Preserve explicit HTML line breaks, including empty interior slots.
    html = node.decode_contents()
    return tuple(BeautifulSoup(s, 'html.parser').get_text(' ', strip=True)
                 for s in re.split(r'<br\s*/?\s*>', html, flags=re.I))


def grid(html):
    """Represent each slot by the original Cell, not just its duplicated text."""
    table = BeautifulSoup(html, 'html.parser').find('table')
    if table is None:
        return []
    rows = [r for r in table.find_all('tr') if r.find_parent('table') is table]
    slots = {}
    for i, tr in enumerate(rows):
        j = 0
        for tag in tr.find_all(['td','th'], recursive=False):
            while (i,j) in slots:
                j += 1
            rs, cs = int(tag.get('rowspan', 1)), int(tag.get('colspan', 1))
            if not (1 <= rs <= 500 and 1 <= cs <= 30):
                raise ValueError(f'Unsupported span at HTML row {i}: {rs}x{cs}')
            if i + rs > len(rows):
                raise ValueError(f'Rowspan extends beyond table at row {i}')
            cell = Cell(i,j,cell_parts(tag),rs,cs,tag.name)
            for rr in range(i,i+rs):
                for cc in range(j,j+cs):
                    if (rr,cc) in slots:
                        raise ValueError(f'Overlapping cells at {rr},{cc}')
                    slots[rr,cc] = cell
            j += cs
    return [[slots.get((i,j)) for j in range(max((c for r,c in slots if r == i),default=-1)+1)]
            for i in range(len(rows))]


def classify(row, i):
    if not row or not any(c and c.text for c in row):
        return 'blank'
    fresh = [c for j,c in enumerate(row) if c and c.origin_row == i and c.origin_col == j]
    first = row[0].text if row[0] else ''
    if len(fresh) == 1 and fresh[0].colspan > 1:
        return 'heading_or_note'
    if any(c.tag == 'th' for c in fresh) or re.search(r'\b(NOMS|COMMUNES|POPULATION|CANTON|ARRONDISSEMENT)\b', first, re.I):
        return 'heading_or_header'
    if len(row) != 9:
        return 'unexpected_width'
    if any(c and c.colspan != 1 for c in row):
        return 'unexpected_colspan'
    if re.search(r'\b(TOTAL|TOTAUX|REPORT|REPORTER)\b', first, re.I):
        return 'subtotal'
    # Require fresh numeric evidence in the core columns, not in tax detail.
    fresh_core = sum(bool(c and c.origin_row == i and re.search(r'\d',c.text)) for c in row[1:6])
    fresh_tax = any(c and c.origin_row == i and c.text for c in row[6:8])
    inherited = row[0] is not None and row[0].origin_row < i
    if inherited and fresh_core == 0 and fresh_tax:
        return 'rowspan_tax_continuation'
    if inherited:
        return 'uncertain_inherited_row'
    if fresh_core >= 2 and re.search(r'[^\W\d_]', first):
        return 'municipal_anchor'
    if fresh_core >= 2 and not first:
        return 'unnamed_core_or_subtotal'
    if fresh_core == 0 and fresh_tax:
        return 'explicit_tax_only'
    return 'uncertain_row'


def classify_masked(row, i):
    """Recognise only supported masked layouts; names may be unreadable.

    In the pilot Mistral retained either two empty tax slots (9 columns)
    or one empty combined tax slot (8 columns). Never interpret a nonempty
    tax slot as a municipal variable or as an observed tax record.
    """
    if not row or not any(c and c.text for c in row):
        return 'blank'
    fresh = [c for j,c in enumerate(row)
             if c and c.origin_row == i and c.origin_col == j]
    first = row[0].text if row[0] else ''
    if len(fresh) == 1 and fresh[0].colspan > 1:
        return 'heading_or_note'
    if any(c.tag == 'th' for c in fresh) or re.search(
            r'\b(NOMS|COMMUNES|POPULATION|CANTON|ARRONDISSEMENT)\b', first, re.I):
        return 'heading_or_header'
    if len(row) not in (8, 9):
        return 'unexpected_width'
    if any(c is None or c.origin_row != i or c.rowspan != 1
           or c.colspan != 1 for c in row):
        return 'uncertain_masked_structure'
    if any(c.text for c in row[6:-1]):
        return 'unexpected_masked_tax_content'
    if re.search(r'\b(TOTAL|TOTAUX|REPORT|REPORTER)\b', first, re.I):
        return 'subtotal'
    numeric = [bool(re.fullmatch(r'\d[\d ,.]*', c.text)) for c in row[1:6]]
    # Do not rely on readable names. Do not silently drop uncertain rows.
    if all(numeric):
        return 'municipal_anchor'
    if sum(numeric) >= 2:
        return 'possible_subtotal_or_incomplete_core'
    return 'uncertain_row'


def audit(caches, out, variant):
    municipal, taxes, rows, summary = [], [], [], []
    for path in caches:
        doc = read_json(path)
        spec = (doc['year'], doc['pdf_page'], doc['side'], doc['panel'])
        prefix = stem(spec)
        counts = Counter()
        names = Counter()
        issues = []
        entry_numbers = defaultdict(int)
        for pi,page in enumerate(doc['response']['pages']):
            md = str(page.get('markdown') or '')
            if 'box_2d' in md and '<table' in md.lower():
                issues.append('inline_table_annotation_not_parsed')
            for ti,table in enumerate(page.get('tables') or []):
                table_id = str(table.get('id', ti))
                try:
                    matrix = grid(table.get('content',''))
                except ValueError as exc:
                    issues.append(f'{table_id}: {exc}')
                    continue
                anchors = {}
                last_anchor = ''
                last_name = ''
                for i,row in enumerate(matrix):
                    typ = classify_masked(row,i) if variant == 'masked' else classify(row,i)
                    counts[typ] += 1
                    rid = f'{prefix}:{variant}:{pi}:{ti}:{i}'
                    meta = dict(zip(META, (*spec, doc.get('source_pdf',''), doc.get('image',''),
                                          doc.get('model',''), variant,pi,table_id,i)))
                    def text(j):
                        return row[j].text if j < len(row) and row[j] else ''
                    parent = ''
                    suggested = ''
                    relation = ''
                    if typ == 'municipal_anchor':
                        parent = rid
                        relation = 'same_html_row'
                        last_anchor, last_name = rid, text(0)
                        anchors[i] = rid
                        names[text(0)] += 1
                        municipal.append({**meta,'source_row_id':rid, **dict(zip(CORE,[text(j) for j in range(6)])),
                                          'revenus_bureau_bienfaisance_raw':text(len(row)-1),
                                          'core_status':'unverified_ocr'})
                    elif typ == 'rowspan_tax_continuation':
                        # Verify the inherited core cells belong to the same anchor.
                        origins = {c.origin_row for c in row[:6] if c and c.text}
                        if len(origins)==1 and next(iter(origins)) in anchors:
                            parent = anchors[next(iter(origins))]
                            relation = 'inherited_html_span'
                        else:
                            relation = 'unassigned_span'
                    elif typ == 'explicit_tax_only':
                        # A repeated name can itself be hallucinated. Do not assign by adjacency.
                        if last_anchor and (not text(0) or text(0)==last_name):
                            suggested = last_anchor
                        relation = 'unassigned_explicit_continuation'
                    else:
                        last_anchor = last_name = ''
                    rows.append({**meta,'source_row_id':rid,'row_type':typ,
                                 'parent_source_row_id':parent,'suggested_parent_source_row_id':suggested,
                                 'cells_json':dump([None if c is None else dict(row=c.origin_row,col=c.origin_col,
                                     rowspan=c.rowspan,colspan=c.colspan,parts=c.parts) for c in row])})
                    if variant == 'masked' or typ not in {'municipal_anchor','rowspan_tax_continuation','explicit_tax_only'}:
                        continue
                    # Preserve multiline pairs only when lengths agree. Never fill missing values.
                    a,b = [(list(row[j].parts) if row[j] and row[j].origin_row==i else []) for j in (6,7)]
                    if not any(a+b):
                        continue
                    pairs = list(zip(a,b)) if len(a)==len(b) and a else [(dump(a),dump(b))]
                    for k,(amount,expiry) in enumerate(pairs):
                        if not amount and not expiry:
                            continue
                        pair_status = ('unequal_line_counts' if len(a)!=len(b) else
                                       'numeric_pair_unverified' if re.fullmatch(r'\d+',amount) and re.fullmatch(r'\d{4}',expiry)
                                       else 'symbol_or_uncertain')
                        key = parent or rid
                        entry_numbers[key] += 1
                        taxes.append({**meta,'source_row_id':rid,'parent_source_row_id':parent,
                                      'suggested_parent_source_row_id':suggested,'association_status':relation,
                                      'entry_number':entry_numbers[key],'line_index':k,'centimes_raw':amount,
                                      'expiry_raw':expiry,'pair_status':pair_status,
                                      'amount_parts_json':dump(a),'expiry_parts_json':dump(b)})
        if variant == 'masked':
            issues.append('extraordinary_taxes_not_observed_in_masked_pass')
            for typ in ('possible_subtotal_or_incomplete_core', 'unexpected_width',
                        'unexpected_masked_tax_content', 'uncertain_masked_structure'):
                if counts[typ]:
                    issues.append(f'{typ}={counts[typ]}')
        if counts['municipal_anchor']==0:
            issues.append('no_municipal_anchors_reextract_or_review')
        if any(n>1 for n in names.values()):
            issues.append('repeated_names_check_identity')
        summary.append({'panel_key':prefix,'variant':variant,'municipal_anchors':counts['municipal_anchor'],
                        'distinct_raw_names':len(names),'rowspan_tax_continuations':counts['rowspan_tax_continuation'],
                        'explicit_tax_only':counts['explicit_tax_only'],'unnamed_core_or_subtotal':counts['unnamed_core_or_subtotal'],
                        'other_rows':sum(counts.values())-sum(counts[k] for k in ('municipal_anchor','rowspan_tax_continuation','explicit_tax_only','unnamed_core_or_subtotal')),
                        'issues':'; '.join(issues)})
    write_csv(out/'municipal_candidates.csv',municipal,[*META,'source_row_id',*CORE,'revenus_bureau_bienfaisance_raw','core_status'])
    write_csv(out/'extraordinary_tax_candidates.csv',taxes,[*META,'source_row_id','parent_source_row_id','suggested_parent_source_row_id','association_status','entry_number','line_index','centimes_raw','expiry_raw','pair_status','amount_parts_json','expiry_parts_json'])
    write_csv(out/'row_audit.csv',rows,[*META,'source_row_id','row_type','parent_source_row_id','suggested_parent_source_row_id','cells_json'])
    write_csv(out/'panel_summary.csv',summary,['panel_key','variant','municipal_anchors','distinct_raw_names','rowspan_tax_continuations','explicit_tax_only','unnamed_core_or_subtotal','other_rows','issues'])
    for s in summary:
        print(f"{s['panel_key']} | anchors={s['municipal_anchors']} | rowspan={s['rowspan_tax_continuations']} | explicit tax-only={s['explicit_tax_only']} | {s['issues']}")
    print(f'{len(municipal)} municipal candidates; {len(taxes)} raw tax records; {len(rows)} HTML rows -> {out}')


def rules_in_band(image, low, high):
    """Propose long vertical rules in a horizontal band."""
    import cv2
    import numpy as np
    h,w=image.shape[:2]
    # Relative band chosen for these historical page panels; deliberately reviewable.
    y0,y1=round(h*low),round(h*high)
    gray=cv2.cvtColor(image[y0:y1],cv2.COLOR_BGR2GRAY)
    bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    vertical=cv2.morphologyEx(bw,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(9,round((y1-y0)*.24)))))
    score=(vertical>0).sum(axis=0)
    peaks=np.where(score>max(8,(y1-y0)*.22))[0]
    groups=np.split(peaks,np.where(np.diff(peaks)>max(2,round(w*.005)))[0]+1)
    lines=[int(g[np.argmax(score[g])]) for g in groups if len(g)]
    return lines


def header_rules(image):
    return rules_in_band(image,.06,.15)

def estimate_drift(image, lines):
    """Fit horizontal drift using strong core-column rules, excluding tax details."""
    import numpy as np
    h,w=image.shape[:2]
    refs=[x for x in lines if .15<x/w<.70]
    samples=[(.105,0.0)]
    for center in (.30,.50,.70,.85):
        local=rules_in_band(image,center-.07,center+.07)
        diffs=[]
        for x in refs:
            near=min(local,key=lambda p:abs(p-x),default=-99999)
            if abs(near-x)<.05*w: diffs.append(near-x)
        if len(diffs)>=3 and np.median(np.abs(np.array(diffs)-np.median(diffs)))<.012*w:
            samples.append((center,float(np.median(diffs))/w))
    if len(samples)<3: return None
    x=np.array([v[0]-.105 for v in samples]); y=np.array([v[1] for v in samples])
    slope=float(np.dot(x,y)/np.dot(x,x))
    if abs(slope)>.10 or max(abs(y-slope*x))>.015: return None
    return slope

def propose_bounds(lines,w):
    # This prior is estimated from the three supplied review screenshots only.
    # Refuse ambiguous proposals rather than guessing arbitrary boundaries.
    choices=[]
    for a,b,c in zip(lines,lines[1:],lines[2:]):
        x,y,z=a/w,b/w,c/w
        if .65<x<.84 and .72<y<.91 and .80<z<.99 and .035<y-x<.12 and .035<z-y<.12:
            score=abs(x-.76)+abs(y-.82)+abs(z-.90)+abs((y-x)-(z-y))
            choices.append((score,a,c))
    choices.sort()
    if not choices or (len(choices)>1 and choices[1][0]-choices[0][0]<.025):
        return None
    _,a,c=choices[0]
    return [a/w,c/w,a/w,c/w]


def prepare(root,out,caches,bounds_file):
    import cv2
    import numpy as np
    overrides=read_json(bounds_file) if bounds_file else {}
    manifest=[]
    for p in caches:
        doc=read_json(p)
        key=stem((doc['year'],doc['pdf_page'],doc['side'],doc['panel']))
        source=root/doc['image']
        if digest(source)!=doc['image_sha256']:
            raise ValueError(f'{key}: original panel hash differs from existing OCR cache')
        im=cv2.imread(str(source),cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError(f'Cannot decode {source}')
        h,w=im.shape[:2]
        lines=header_rules(im)
        proposed=propose_bounds(lines,w)
        drift=estimate_drift(im,lines)
        if proposed is not None and drift is not None:
            a,c,_,_=proposed
            proposed=[a-.105*drift,c-.105*drift,a+.895*drift,c+.895*drift]
        elif drift is None:
            proposed=None
        override=overrides.get(key)
        bounds=override.get('bounds',proposed) if isinstance(override,dict) else (override if override is not None else proposed)
        body_fraction=float(override.get('body_start_fraction',.205)) if isinstance(override,dict) else .205
        preserve=override.get('preserve_y',[]) if isinstance(override,dict) else []
        if not (0<body_fraction<.5) or any(not 0<=a<b<=1 for a,b in preserve):
            raise ValueError(f'{key}: invalid body_start_fraction or preserve_y')
        preview=im.copy()
        for x in lines:
            cv2.line(preview,(x,0),(x,h-1),(255,100,0),1)
            cv2.putText(preview,f'{x/w:.3f}',(max(0,x-20),max(14,round(h*.025))),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,100,0),1,cv2.LINE_AA)
        record={'panel_key':key,'source_cache':str(p.resolve()),'source_image':str(source.resolve()),
                'source_sha256':doc['image_sha256'],'header_rule_fractions':[round(x/w,5) for x in lines],
                'bounds':bounds,'estimated_drift':drift,'status':'needs_bounds' if bounds is None else 'needs_visual_review'}
        masked_path=out/'images'/f'{key}_masked.png'
        if bounds is not None:
            lt,rt,lb,rb=map(float,bounds)
            if not (0<lt<rt<1 and 0<lb<rb<1 and .04<rt-lt<.30 and .04<rb-lb<.30):
                raise ValueError(f'{key}: invalid bounds [left_top,right_top,left_bottom,right_bottom]')
            # Keep full header and row positions. Mask ONLY the body of columns 7 and 8.
            # Default body start is a conservative approximation to review visually.
            body=round(h*body_fraction)
            def interp(top,bottom,y): return round(w*(top+(bottom-top)*y/(h-1)))
            poly=np.array([[interp(lt,lb,body),body],[interp(rt,rb,body),body],
                           [round(rb*w),h-1],[round(lb*w),h-1]],np.int32)
            masked=im.copy()
            cv2.fillPoly(masked,[poly],(255,255,255))
            for a,b in preserve:
                masked[round(h*a):round(h*b)]=im[round(h*a):round(h*b)]
            cv2.polylines(preview,[poly],True,(0,0,255),max(2,round(w*.003)))
            masked_path.parent.mkdir(parents=True,exist_ok=True)
            if not cv2.imwrite(str(masked_path),masked): raise OSError(masked_path)
            record.update(masked_image=str(masked_path.resolve()),masked_sha256=digest(masked_path),body_start_fraction=body_fraction,preserve_y=preserve)
        preview_path=out/'images'/f'{key}_review.png'
        preview_path.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(preview_path),preview): raise OSError(preview_path)
        manifest.append(record)
        print(key,record['status'],bounds)
    write_json(out/'mask_manifest.json',manifest)
    print('Inspect the actual masked PNGs and red outlines before any paid request.')


def run_ocr(out,execute):
    manifest=read_json(out/'mask_manifest.json')
    if len(manifest)!=len(PILOT) or {r['panel_key'] for r in manifest}!={stem(s) for s in PILOT}:
        raise ValueError('This pilot only permits the three specified panels')
    tasks=[]
    for r in manifest:
        if r['status']!='needs_visual_review':
            raise ValueError(f"{r['panel_key']}: supply mask bounds first")
        src=Path(r['source_image']); image=Path(r['masked_image'])
        if digest(src)!=r['source_sha256'] or digest(image)!=r['masked_sha256']:
            raise ValueError('An image changed after preparation; regenerate manifest')
        orig=read_json(r['source_cache'])
        target=out/'masked_cache'/f"{r['panel_key']}.json"
        old=read_json(target) if target.exists() else {}
        if old.get('image_sha256')==r['masked_sha256'] and old.get('model')==orig['model']:
            print('Cache hit:',r['panel_key']); continue
        tasks.append((r,image,orig,target))
    print(f'{len(tasks)} new OCR requests; existing production caches untouched')
    if not execute:
        print('DRY RUN ONLY. Add --execute after inspecting all three masks.')
        return
    from situation_financiere import api_ocr
    for r,image,orig,target in tasks:
        response=api_ocr(image,orig['model'])
        write_json(target,{**orig,'segmentation_source':'experiment_masked_tax_columns',
                           'image':str(image),'image_sha256':r['masked_sha256'],
                           'original_image_sha256':r['source_sha256'],'mask_bounds':r['bounds'],
                           'extracted_at_utc':datetime.now(timezone.utc).isoformat(),'response':response})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path)
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('audit'); a.add_argument('--cache',type=Path,nargs='+'); a.add_argument('--variant',choices=['baseline','masked'],default='baseline')
    b=sub.add_parser('prepare'); b.add_argument('--bounds-file',type=Path)
    c=sub.add_parser('ocr'); c.add_argument('--execute',action='store_true')
    args=p.parse_args(); root=args.root.resolve(); out=(args.out or root/'derived/situation_financiere/experiment_ocr_v3').resolve()
    if args.command=='audit':
        caches=args.cache or (default_caches(root) if args.variant=='baseline' else [out/'masked_cache'/f'{stem(s)}.json' for s in PILOT])
        audit(caches,out/args.variant,args.variant)
    elif args.command=='prepare': prepare(root,out,default_caches(root),args.bounds_file)
    else: run_ocr(out,args.execute)

if __name__=='__main__':
    main()
