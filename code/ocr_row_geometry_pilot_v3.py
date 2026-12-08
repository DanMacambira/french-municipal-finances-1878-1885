#!/usr/bin/env python3
"""Independent experimental municipal row detection with paired-rule header audit.

From repository root:
  .venv/bin/python code/ocr_row_geometry_pilot_v3.py --year 1882

Reads original accepted panel PNGs and column_geometry_v2/<year>/column_geometry.json.
Never calls OCR, never reads an expected OCR row count, never edits production data.
Outputs geometric proposals, not validated municipal identities or tax assignments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks

HEIGHT = 2048
RULES = ('population_left', 'area_left', 'annual_revenue_left',
         'centime_value_left', 'total_centimes_left')
COLS = ('population', 'area', 'annual_revenue', 'centime_value')


def curve(path, height, width):
    """Use exactly the Stage 2 normalized-height polynomial convention."""
    u = 2 * (np.arange(height) + .5) / height - 1
    lo, hi = path['active_y_range']
    valid = (u >= lo) & (u <= hi)
    x = np.polyval(path['coefficients'], np.clip(u, lo, hi)) * width
    return x, valid


def extract_strip(gray, left, right):
    h, w = gray.shape
    x0, valid0 = curve(left, h, w)
    x1, valid1 = curve(right, h, w)
    valid = valid0 & valid1 & (x1 - x0 > 15)
    if not valid.any():
        raise ValueError('No common column support')
    n = max(16, int(np.median((x1-x0)[valid])))
    # Interior only: exclude the printed vertical rules, following each boundary.
    margin = max(2, round(n * .045))
    if n < 2*margin+10:
        raise ValueError('Narrow column')
    x = x0[:, None] + (x1-x0)[:, None] * np.linspace(margin/n, 1-margin/n, n-2*margin)[None, :]
    y = np.broadcast_to(np.arange(h)[:, None], x.shape)
    strip = cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    strip[~valid] = 255
    return strip, valid


def measure_strip(strip, valid):
    h,w = strip.shape
    ink = cv2.threshold(strip, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    long_h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT,(max(10,round(w*.52)),1)))
    long_v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(18,round(h*.011)))))
    text = cv2.bitwise_and(ink, cv2.bitwise_not(long_h|long_v))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(text, 8)
    # Estimate character height from plausible printed glyphs, not OCR row count.
    plausible = ((stats[:,cv2.CC_STAT_HEIGHT]>=4)&(stats[:,cv2.CC_STAT_HEIGHT]<=round(h*.016)) &
                 (stats[:,cv2.CC_STAT_WIDTH]>=2)&(stats[:,cv2.CC_STAT_WIDTH]<=round(w*.8)) &
                 (stats[:,cv2.CC_STAT_AREA]>=7))
    plausible[0]=False
    size = float(np.median(stats[plausible,cv2.CC_STAT_HEIGHT])) if plausible.any() else 10.
    clean = plausible[labels]
    profile = gaussian_filter1d(clean.sum(axis=1).astype(float), max(1.,size*.16))
    horizontal = (long_h>0).mean(axis=1)
    profile[~valid]=0
    return profile, horizontal, size, clean


def cluster_positions(points, tolerance):
    """Clusters independently detected y positions; no expected row count."""
    groups=[]
    for y,c in sorted(points):
        if groups and y-np.median([p[0] for p in groups[-1]])<=tolerance and c not in {p[1] for p in groups[-1]}:
            groups[-1].append((y,c))
        else:
            groups.append([(y,c)])
    return groups


def find_header(gray):
    """Propose the bottom of the tall column header from paired printed rules.

    Detect independently of the supported y interval of any column polynomial.
    Short horizontal segments in separate x strips tolerate local slant. Layout
    ranges are broad priors for this publication, not authority to invent a cut.
    """
    h, w = gray.shape
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    horizontal = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, round(w*.035)), 1))) > 0
    bounds = np.linspace(round(w*.05), round(w*.95), 19).astype(int)
    traces = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right <= left:
            continue
        local = horizontal[:, left:right].mean(axis=1)
        traces.append(maximum_filter1d(local, size=max(5, round(h*.012))) >= .38)
    if not traces:
        return None, [], {'header_method': 'paired_horizontal_rules_unresolved'}
    support = np.mean(traces, axis=0)
    indices = np.flatnonzero(support >= .5)
    peaks = []
    for run in np.split(indices, np.flatnonzero(np.diff(indices)>1)+1):
        if not len(run):
            continue
        values = support[run]
        best = run[values >= values.max() - .001]
        peaks.append((int(round(np.median(best))), float(values.max())))
    pairs = []
    for top, top_support in peaks:
        if not h*.015 <= top <= h*.44 or top_support < .65:
            continue
        for bottom, bottom_support in peaks:
            gap = (bottom-top)/h
            if not .075 <= gap <= .18 or bottom > h*.59 or bottom_support < .65:
                continue
            score = top_support + bottom_support - .8*abs(gap-.12) - .4*top/h
            pairs.append((score, top, bottom, top_support, bottom_support))
    pairs.sort(reverse=True)
    metadata = {
        'header_method': 'paired_horizontal_rules_unresolved',
        'header_top_fraction': None,
        'header_score': None,
        'header_pairs': [
            {'top_fraction': (t+.5)/h, 'bottom_fraction': (b+.5)/h,
             'top_support': ts, 'bottom_support': bs, 'score': float(sc)}
            for sc,t,b,ts,bs in pairs
        ]
    }
    if not pairs:
        return None, [p[0] for p in peaks], metadata
    best = pairs[0]
    # Do not silently choose between different plausible headers.
    competitor = next((p for p in pairs[1:] if abs(p[2]-best[2]) > h*.015), None)
    if competitor is not None and best[0]-competitor[0] < .15:
        metadata['header_method'] = 'paired_horizontal_rules_ambiguous'
        return None, [p[0] for p in peaks], metadata
    score, top, bottom, _, _ = best
    metadata.update(header_method='paired_horizontal_rules',
                    header_top_fraction=(top+.5)/h, header_score=float(score))
    return bottom, [p[0] for p in peaks], metadata


def outside_support_bands(vertical, common, header, size):
    """Flag visible rule activity outside the verified geometry interval.

    This is only a coverage warning, not a row count or permission to
    extrapolate any polynomial. Ignore header and page-edge regions.
    """
    h,w = vertical.shape
    if header is None:
        return []
    band = max(25, round(h*.033))
    start = max(header+round(size), round(h*.025))
    stop = round(h*.98)
    lo, hi = round(w*.05), round(w*.95)
    flagged = []
    for y0 in range(start, stop, band):
        y1 = min(stop, y0+band)
        if y1-y0 < band*.7 or common[y0:y1].mean() > .15:
            continue
        density = vertical[y0:y1, lo:hi].mean(axis=0)
        peaks, _ = find_peaks(density, height=.28,
                              distance=max(4, round(w*.018)))
        if len(peaks) >= 4:
            flagged.append({'start_fraction': y0/h, 'end_fraction': y1/h,
                            'rule_peaks': int(len(peaks))})
    return flagged


def estimate_shift(reference, target, valid, size):
    """Local vertical offsets across columns, using profile agreement only.

    This is not a full 2D dewarp. Weak or competing offset estimates are kept
    as uncertain, and matching uses a bounded tolerance instead.
    """
    h=len(reference)
    a=np.flatnonzero(valid)
    if len(a)==0:return np.zeros(h),0
    shifts=[]; max_shift=max(5,round(size*1.4)); half=max(60,round(h*.075))
    for y in np.arange(a[0]+half//2,a[-1]+1,max(40,half)):
        lo=max(a[0],y-half,max_shift); hi=min(a[-1]+1,y+half,h-max_shift)
        if hi-lo<60:continue
        r=reference[lo:hi];r=r-r.mean();rn=np.linalg.norm(r)
        if rn<1e-8:continue
        vals=[]
        for s in range(-max_shift,max_shift+1):
            t=target[lo+s:hi+s];t=t-t.mean()
            vals.append(float(np.dot(r,t)/(rn*max(np.linalg.norm(t),1e-8))))
        k=int(np.argmax(vals)); score=vals[k]
        if score>=.43 and abs(k-max_shift)<max_shift:
            shifts.append((y,k-max_shift,score))
    if not shifts:return np.zeros(h),0
    # Interpolate estimates within the body; bounded, locally varying shift.
    return np.interp(np.arange(h),[x[0] for x in shifts],[x[1] for x in shifts]),len(shifts)


def detect(gray, record):
    h,w=gray.shape
    paths=record.get('paths') or {}
    measured={}; strips={}; valids={}
    for c,l,r in zip(COLS,RULES,RULES[1:]):
        if paths.get(l) and paths.get(r):
            strip,valid=extract_strip(gray,paths[l],paths[r])
            measured[c]=measure_strip(strip,valid); strips[c]=strip;valids[c]=valid
    if not all(c in measured for c in COLS[:2]):
        raise ValueError('Population and area boundaries unavailable')
    common=valids['population']&valids['area']
    if not common.any():raise ValueError('No supported population-area overlap')
    header,header_rules,header_meta=find_header(gray)
    body=common.copy()
    if header is not None:body[:header+max(3,round(measured['population'][2]*.55))]=False
    size=float(np.median([m[2] for m in measured.values()]))
    shifts={};shift_count={}; peaks={}
    ref=measured['population'][0]
    for c,m in measured.items():
        valid=body&valids[c]
        if c=='population':offset=np.zeros(h);n=0
        else:offset,n=estimate_shift(ref,m[0],valid,size)
        shifts[c]=offset;shift_count[c]=n
        p=m[0].copy();p[~valid]=0
        # Adaptive peak strength; allow faint numerical rows, then require
        # agreement across columns and local grid evidence.
        nonzero=p[p>1.]
        if not len(nonzero):peaks[c]=[];continue
        floor=max(2.4,float(np.quantile(nonzero,.55))*.45)
        loc,_=find_peaks(p,height=floor,prominence=max(1.7,floor*.62),distance=max(6,round(size*.9)))
        peaks[c]=[(int(y),float(y-offset[y]),float(p[y])) for y in loc if valid[y]]
    # Long vertical rules near the proposed row distinguish headings from data.
    binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    vertical=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(27,round(size*2.7)))))>0
    def grid(y):
        # Assess actual printed-rule evidence at the fitted boundary, not just
        # whether a fitted polynomial exists.
        span=max(9,round(size*1.6));lo=max(0,y-span);hi=min(h,y+span+1)
        count=0
        for key in RULES:
            path=paths.get(key)
            if not path:continue
            xx,ok=curve(path,h,w)
            if not ok[y]:continue
            xs=np.rint(xx[lo:hi]).astype(int)
            rad=max(3,round(w*.007))
            hits=[]
            for yy,x in zip(range(lo,hi),xs):
                hits.append(bool(vertical[yy,max(0,x-rad):min(w,x+rad+1)].any()))
            if np.mean(hits)>=.58:count+=1
        return count
    pts=[(aligned,c) for c,values in peaks.items() for y,aligned,p in values]
    groups=cluster_positions(pts,max(4,round(size*.65)))
    rows=[]
    for group in groups:
        # Keep multi-column candidates; unmatched individual peaks are counted
        # separately in the panel audit rather than silently promoted.
        if len(group)<2:continue
        keys={c for _,c in group};y=int(round(np.median([p[0] for p in group])))
        if not 0<=y<h or not body[y]:continue
        support=grid(y)
        full=all(c in keys for c in COLS)
        if support<min(3,sum(bool(paths.get(k)) for k in RULES)):kind='heading_or_non_table'
        elif full and header is not None:kind='municipal_anchor_proposal'
        elif ({'population','area'}<=keys and len(keys)>=3
              and any(c not in valids or not valids[c][y] for c in COLS)):
            kind='missing_core_column_support'
        elif {'population','area'}<=keys and 'centime_value' not in keys:kind='possible_subtotal_or_incomplete'
        else:kind='uncertain_row'
        coords={c:min(peaks[c],key=lambda p:abs(p[1]-aligned))[0] for aligned,c in group}
        rows.append(dict(y=y,y_fraction=(y+.5)/h,kind=kind,grid_support=support,
                         column_support=len(keys),column_y=coords))
    # Retain exact original image coordinates by using normalized fractions.
    meta={'header_y_fraction':None if header is None else (header+.5)/h,
          'header_rule_candidates':[round((y+.5)/h,6) for y in header_rules],
          'supported_y_fraction':[float(np.flatnonzero(common)[0]/h),float((np.flatnonzero(common)[-1]+1)/h)],
          'character_height_work_px':round(size,2),'available_columns':list(measured),
          'local_offset_support':shift_count,'independent_peak_counts':{c:len(v) for c,v in peaks.items()},
          'single_column_peaks':sum(len(g)==1 for g in groups),
          'outside_support_rule_bands':outside_support_bands(vertical,common,header,size),
          **header_meta}
    return rows,meta


def preview(gray,record,rows,meta,path):
    h,w=gray.shape
    canvas=cv2.copyMakeBorder(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),0,0,0,135,cv2.BORDER_CONSTANT,value=(255,255,255))
    rank=0
    for r in rows:
        y=r['y'];kind=r['kind']
        if kind=='municipal_anchor_proposal':rank+=1;label=f'ROW? {rank:02d}';color=(30,155,30)
        elif kind=='possible_subtotal_or_incomplete':label='SUBTOTAL?';color=(0,140,235)
        elif kind=='missing_core_column_support':label='PARTIAL?';color=(180,85,0)
        elif kind=='heading_or_non_table':label='HEADING?';color=(140,100,80)
        else:label='CHECK';color=(180,30,180)
        pts=[]
        for c,yy in r['column_y'].items():
            i=COLS.index(c);l=record['paths'][RULES[i]];rr=record['paths'][RULES[i+1]]
            u=2*(yy+.5)/h-1
            x=int(round(w*(np.polyval(l['coefficients'],u)+np.polyval(rr['coefficients'],u))/2))
            cv2.circle(canvas,(x,yy),4,color,-1);pts.append((x,yy))
        if len(pts)>1:cv2.polylines(canvas,[np.array(sorted(pts),np.int32)],False,color,1)
        cv2.putText(canvas,label,(w+3,y+4),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
    if meta['header_y_fraction'] is not None:
        y=round(h*meta['header_y_fraction']);cv2.line(canvas,(0,y),(w,y),(220,110,0),2)
    for f in meta['supported_y_fraction']:
        y=min(h-1,round(h*f));cv2.line(canvas,(0,y),(w,y),(150,150,150),1)
    for band in meta['outside_support_rule_bands']:
        y0=round(h*band['start_fraction']); y1=min(h-1,round(h*band['end_fraction']))
        cv2.line(canvas,(w+2,y0),(w+2,y1),(0,0,220),3)
    if not cv2.imwrite(str(path),canvas):raise OSError(f'Cannot write {path}')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--year',type=int,required=True)
    parser.add_argument('--geometry',type=Path,help='Explicit column_geometry.json, for isolated tests')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args(argv)
    base=args.root.resolve()/'derived/situation_financiere/experiment_ocr_v3'
    manifest=(args.geometry or base/'column_geometry_v2'/str(args.year)/'column_geometry.json').resolve()
    out=(args.out or base/'row_geometry_v3'/str(args.year)).resolve()
    protected=args.root.resolve()/'derived/situation_financiere'
    if out==manifest.parent or any(out==protected/f or protected/f in out.parents for f in ('table_panels','split_pages','ocr','output','econometric_export_v2','experiment_ocr_v3/column_geometry','experiment_ocr_v3/column_geometry_v2','experiment_ocr_v3/row_geometry_v2')):
        parser.error('Choose an independent experiment output folder')
    records=json.loads(manifest.read_text(encoding='utf-8'))
    if not records or len({r['panel'] for r in records})!=len(records):parser.error('Invalid geometry manifest')
    out.mkdir(parents=True,exist_ok=True)
    all_rows=[]; summaries=[];details=[]
    for r in records:
        name=r['panel'];src=Path(r['image']); path=out/f'{name}_rows.png';path.unlink(missing_ok=True)
        summary=dict(panel=name,geometry_status=r['status'],status='needs_review',municipal_anchor_proposals=0,possible_subtotals_or_incomplete=0,uncertain_rows=0,heading_candidates=0,missing_core_column_support=0,header_y_fraction='',header_top_fraction='',header_method='',header_score='',supported_y_start='',supported_y_end='',outside_support_rule_bands=0,available_columns='',error='')
        try:
            if r['status'] not in ('review_proposed_geometry','partial_rule_trace'):raise ValueError('Unresolved column geometry')
            if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest()!=r.get('image_sha256'):raise ValueError('Original source missing or hash mismatch')
            gray=cv2.imread(str(src),cv2.IMREAD_GRAYSCALE)
            if gray is None:raise ValueError('Cannot decode original panel')
            h,w=gray.shape
            if (h,w)!=(r['height'],r['width']):raise ValueError('Image dimension mismatch')
            gray=cv2.resize(gray,(round(w*HEIGHT/h),HEIGHT),interpolation=cv2.INTER_AREA if h>HEIGHT else cv2.INTER_CUBIC)
            rows,meta=detect(gray,r)
            preview(gray,r,rows,meta,path)
            n_anchors=sum(v['kind']=='municipal_anchor_proposal' for v in rows)
            status = ('header_unresolved' if meta['header_y_fraction'] is None else
                      'no_municipal_anchors' if n_anchors == 0 else
                      'review_proposed_rows')
            summary.update(status=status,
                municipal_anchor_proposals=n_anchors,
                possible_subtotals_or_incomplete=sum(v['kind']=='possible_subtotal_or_incomplete' for v in rows),
                uncertain_rows=sum(v['kind']=='uncertain_row' for v in rows),heading_candidates=sum(v['kind']=='heading_or_non_table' for v in rows),
                missing_core_column_support=sum(v['kind']=='missing_core_column_support' for v in rows),
                header_y_fraction=meta['header_y_fraction'],header_top_fraction=meta.get('header_top_fraction'),
                header_method=meta['header_method'],header_score=meta.get('header_score'),
                outside_support_rule_bands=len(meta['outside_support_rule_bands']),supported_y_start=meta['supported_y_fraction'][0],supported_y_end=meta['supported_y_fraction'][1],available_columns=';'.join(meta['available_columns']))
            rank=0
            for i,v in enumerate(rows,1):
                if v['kind']=='municipal_anchor_proposal':rank+=1;rr=rank
                else:rr=''
                all_rows.append(dict(panel=name,candidate_index=i,row_rank_proposal=rr,y_fraction=round(v['y_fraction'],8),kind=v['kind'],grid_support=v['grid_support'],column_support=v['column_support'],column_y_fractions=json.dumps({c:round((y+.5)/HEIGHT,8) for c,y in v['column_y'].items()})))
            details.append(dict(panel=name,image_sha256=r['image_sha256'],**meta))
        except (ValueError,OSError,cv2.error) as e:summary['error']=str(e)
        summaries.append(summary);print(f"{name} | {summary['municipal_anchor_proposals']} rows? | {summary['status']} {summary['error']}")
    for fn,data,fields in [('panel_summary.csv',summaries,list(summaries[0])),('row_anchors.csv',all_rows,['panel','candidate_index','row_rank_proposal','y_fraction','kind','grid_support','column_support','column_y_fractions'])]:
        with (out/fn).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(data)
    (out/'row_geometry.json').write_text(json.dumps(details,indent=2,allow_nan=False),encoding='utf-8')
    print(f'{len(summaries)} panels | no OCR. Review: {out}')


if __name__=='__main__':main()
