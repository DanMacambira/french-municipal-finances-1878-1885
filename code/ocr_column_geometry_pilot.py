#!/usr/bin/env python3
"""Experimental internal-column geometry audit. No OCR; no production writes.

Install alongside split_tables.py and segmentation_runtime.py.
From the repository root:
  .venv/bin/python code/ocr_column_geometry_pilot.py --year 1882

This reads accepted Stage 2 images only, keeps original pixel coordinates,
uses the same normalized polynomial representation as Stage 2, and writes
review overlays plus a machine-readable geometry manifest. The nine-column
layout is a structural prior; individual rule locations require ink evidence.
The output is NOT approval to mask or OCR a panel.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks
from split_tables import CutPath, _fit_robust

# Broad layout prior, learned from the earlier three-panel experiment.
# Affine shift/scale plus local tolerances permit different margins and widths.
# Column order comes from the printed source, not a per-year pixel template.
PRIORS = np.array([.20,.305,.425,.55,.66,.735,.80,.88])
LABELS = ('population_left','area_left','annual_revenue_left','centime_value_left',
          'total_centimes_left','extraordinary_left','expiry_left','charity_left')
WORK_HEIGHT = 2048


def rule_bands(gray):
    h,w=gray.shape
    binary = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    rules = cv2.morphologyEx(binary,cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(11,round(h*.009)))))
    centers=np.arange(.065,.95,.032)
    bands=[]
    for cy in centers:
        y=round(cy*h); half=round(h*.025)
        prof=(rules[y-half:y+half]>0).mean(axis=0).astype(np.float32)
        prof=cv2.GaussianBlur(prof.reshape(1,-1),(0,0),sigmaX=1.0)[0]
        peaks,_=find_peaks(prof,height=.075,prominence=.045,distance=max(4,round(w*.009)))
        bands.append([(int(x)/w,float(prof[x])) for x in peaks if .07<x/w<.975])
    return centers,bands


def layout_options(band):
    """Find evidence for eight internal rules; never insert missing ones."""
    if len(band)<8:return []
    pos=np.array([p[0] for p in band]); strength=np.array([p[1] for p in band])
    choices={}
    for i,a in enumerate(pos):
        if not .11<a<.34:continue
        for j in range(i+7,len(pos)):
            b=pos[j]
            if not .74<b<.975:continue
            scale=(b-a)/(PRIORS[-1]-PRIORS[0])
            if not .78<=scale<=1.20:continue
            pred=a+scale*(PRIORS-PRIORS[0])
            ix=np.array([int(np.argmin(abs(pos-v))) for v in pred])
            if len(set(ix))!=8 or ix[0]!=i or ix[-1]!=j:continue
            err=abs(pos[ix]-pred)
            if max(err)>.038 or np.min(np.diff(pos[ix]))<.029:continue
            # Penalize distortion and weak/missing lines, favor coherent widths.
            score=float(np.mean(strength[ix]) - 5*np.sqrt(np.mean(err**2))
                       - .20*abs(scale-1) - .30*abs(a-PRIORS[0]))
            if score<.10:continue
            key=tuple(ix)
            choices[key]=(score,pos[ix],strength[ix])
    return sorted(choices.values(),key=lambda x:x[0],reverse=True)


def choose_seed(centers,bands):
    candidates=[]
    for k,(cy,band) in enumerate(zip(centers,bands)):
        if cy>.47:break
        opts=layout_options(band)
        if not opts:continue
        score,xs,ss=opts[0]
        if len(opts)>1 and opts[1][0]>score-.05 and np.max(abs(opts[1][1]-xs))>.025:
            continue
        # Must have corresponding long-rule evidence in another nearby strip.
        support=[]
        for j in (k-2,k-1,k+1,k+2):
            if not 0<=j<len(bands):continue
            support.append(sum(any(abs(px-x)<.018 for px,s in bands[j]) for x in xs))
        if max(support,default=0)<6:continue
        candidates.append((score+.018*max(support)-.10*cy,k,xs,ss))
    if not candidates:raise ValueError('No unambiguous nine-column layout with local ink support')
    candidates.sort(key=lambda t:t[0],reverse=True)
    _,k,xs,ss=candidates[0]
    for score2,k2,x2,_ in candidates[1:]:
        if score2<candidates[0][0]-.06:break
        if np.max(abs(x2-xs))>.050:raise ValueError('Competing column layouts')
    return k,xs,ss


def track_rule(centers,bands,k,x,spacing,seed_strength):
    """Follow one rule, keeping search windows narrower than adjacent columns."""
    points={k:(x,seed_strength)}
    for direction in (-1,1):
        prev=[(k,x)]
        for j in range(k+direction,len(centers) if direction>0 else -1,direction):
            last,p=prev[-1]
            slope=(p-prev[-2][1])/(last-prev[-2][0]) if len(prev)>1 else 0.
            slope=float(np.clip(slope,-.009,.009))
            pred=p+slope*(j-last)
            # Never bridge long gaps or jump across the neighboring rule.
            if abs(j-last)>5:break
            radius=min(.38*spacing,.012+.003*(abs(j-last)-1))
            opts=[(s*np.exp(-.5*((q-pred)/max(.004,radius*.65))**2),q,s)
                  for q,s in bands[j] if abs(q-pred)<=radius]
            if not opts:continue
            opts.sort(reverse=True)
            score,q,s=opts[0]
            if score<.055:continue
            if len(opts)>1 and opts[1][0]>.9*score and abs(opts[1][1]-q)>.008:continue
            points[j]=(q,s);prev.append((j,q))
    keys=sorted(points)
    return np.array([2*centers[j]-1 for j in keys]),np.array([points[j][0] for j in keys])


def fit_rule(y,x):
    """Reuse Stage 2 robust fit on the observed interval, then map back.

    This permits short tables, but does not extrapolate unsupported curvature.
    Degree selection compares all models on the same supported samples.
    """
    if len(x)<9 or np.ptp(y)<.34:raise ValueError('Too little observed rule support')
    lo,hi=float(y.min()),float(y.max()); mid=(lo+hi)/2; scale=(hi-lo)/2
    z=(y-mid)/scale
    choices=[]
    median=float(np.median(x));keep=abs(x-median)<=.0035
    if keep.sum()>=max(9,round(len(x)*.72)) and np.ptp(z[keep])>=1.35:
        coef=np.array([float(np.median(x[keep]))]);err=float(np.sqrt(np.mean((x[keep]-coef[0])**2)))
        choices.append((0,coef,keep,err))
    for degree in (1,2):
        fit=_fit_robust(z,x,degree)
        if fit is not None and fit[2]<=.0035:
            c,m,e=fit;choices.append((degree,c,m,e))
    if not choices:raise ValueError('No sufficiently supported polynomial')
    best=choices[0]
    for candidate in choices[1:]:
        d,c,m,e=candidate; bd,bc,bm,be=best
        common=m & bm
        if common.sum()<8:continue
        old=float(np.sqrt(np.mean((x[common]-np.polyval(bc,z[common]))**2)))
        new=float(np.sqrt(np.mean((x[common]-np.polyval(c,z[common]))**2)))
        # Do not reward a higher degree for simply dropping inconvenient samples.
        if new<=.75*old and old-new>=.0007 and m.sum()>=bm.sum()-1:best=candidate
    degree,coef,keep,err=best
    active=(float(y[keep].min()),float(y[keep].max()))
    full=np.poly1d(coef)(np.poly1d([1/scale,-mid/scale])).c
    return CutPath(('vertical','linear','quadratic')[degree],tuple(map(float,full)),
                   int(keep.sum()),err,float(np.max(abs(np.polyval(full,y[keep])-np.median(x[keep])))),
                   'internal_rule_trace',active)


def detect(image):
    h0,w0=image.shape
    h=WORK_HEIGHT;w=round(w0*h/h0)
    if w<150:raise ValueError('Panel too narrow')
    gray=cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA if h0>h else cv2.INTER_CUBIC)
    centers,bands=rule_bands(gray);k,seed,strength=choose_seed(centers,bands)
    paths=[];samples=[]
    for i,(name,x,s) in enumerate(zip(LABELS,seed,strength)):
        spacing=min(np.diff(seed)[max(0,i-1):min(7,i+1)])
        y,xx=track_rule(centers,bands,k,x,spacing,s)
        samples.append({'label':name,'points':[[float(a),float(b)] for a,b in zip(y,xx)]})
        try:paths.append(fit_rule(y,xx))
        except ValueError:paths.append(None)
    # Only noncrossing, supported fits have provisional geometry; not validated.
    good=[p for p in paths if p is not None]
    status='partial_rule_trace' if len(good)<8 else 'review_proposed_geometry'
    if len(good)==8:
        allx=np.stack([p.fractions(h) for p in good])
        if np.min(np.diff(allx,axis=0))<.018:status='crossing_or_too_close'
    return gray,centers[k],seed,paths,samples,status


def overlay(gray,seed_y,seed,paths,samples,status):
    h,w=gray.shape
    out=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    for i,(x,path,sample) in enumerate(zip(seed,paths,samples)):
        color=(45,165,25) if path is not None else (0,120,255)
        if i in (5,7) and path is not None:color=(25,25,220)
        if path is not None:
            ys=np.arange(h);xx=np.rint(path.fractions(h)*w).astype(int)
            lo,hi=path.active_y_range
            valid=(2*(ys+.5)/h-1>=lo)&(2*(ys+.5)/h-1<=hi)
            xy=np.column_stack([xx[valid],ys[valid]]).astype(np.int32)
            if len(xy)>1:cv2.polylines(out,[xy],False,color,2)
        for y,px in sample['points']:
            cv2.circle(out,(round(px*w),round((y+1)*h/2)),3,color,-1)
        cy=round(seed_y*h)
        cv2.putText(out,f'{i+1}:{path.kind[0] if path else "?"}',(round(x*w)-9,max(15,cy-10)),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
    cv2.rectangle(out,(0,0),(w,25),(255,255,255),-1)
    cv2.putText(out,status,(5,17),cv2.FONT_HERSHEY_SIMPLEX,.44,(0,0,0),1,cv2.LINE_AA)
    return out


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--year',type=int,default=1882)
    ap.add_argument('--dpi',type=int,default=200)
    ap.add_argument('--images',type=Path,nargs='+',help='Explicit test images; not certified production inputs')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args(argv)
    root=args.root.resolve()
    out=(args.out or root/'derived/situation_financiere/experiment_ocr_v3/column_geometry'/str(args.year)).resolve()
    protected=(root/'derived/situation_financiere/table_panels').resolve()
    if out==protected or protected in out.parents:ap.error('Output cannot be inside production table_panels')
    folder=protected/str(args.year)/'accepted'
    if args.images:files=args.images
    else:
        manifest=protected/str(args.year)/'table_split_review.csv'
        if not manifest.is_file():ap.error(f'Missing Stage 2 manifest: {manifest}')
        files=[]
        with manifest.open(newline='',encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if row['status'] not in {'accepted','accepted_single_table'}:continue
                for field in ('table_1','table_2'):
                    if row[field]:
                        p=folder/Path(row[field]).name
                        if p.name.endswith(f'_{args.dpi}dpi.png'):files.append(p)
    if not files:ap.error('No panels selected')
    if len({p.stem for p in files})!=len(files):ap.error('Duplicate panel identifiers')
    out.mkdir(parents=True,exist_ok=True)
    records=[];summaries=[]
    for p in files:
        review=out/f'{p.stem}_rules.png'
        review.unlink(missing_ok=True)
        record={'panel':p.stem,'image':str(p.resolve()),'source_kind':'explicit_test' if args.images else 'accepted_stage2'}
        try:
            im=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
            if im is None:raise ValueError('Cannot read image')
            record.update(image_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),height=im.shape[0],width=im.shape[1])
            gray,sy,seed,paths,samples,status=detect(im)
            record.update(seed_y_fraction=float(sy),seed_x_fractions=seed.tolist(),status=status,
                          paths={name:asdict(path) if path else None for name,path in zip(LABELS,paths)},samples=samples)
            if not cv2.imwrite(str(review),overlay(gray,sy,seed,paths,samples,status)):raise OSError('Cannot write overlay')
            counts=[sum(path is not None and path.kind==k for path in paths) for k in ('vertical','linear','quadratic')]
            err=''
        except (ValueError,OSError,cv2.error) as e:
            status='needs_review';counts=[0,0,0];err=str(e);record.update(status=status,error=err)
        records.append(record)
        summary=dict(panel=p.stem,status=status,fitted_rules=sum(counts),vertical=counts[0],linear=counts[1],quadratic=counts[2],error=err)
        summaries.append(summary)
        print(f'{p.stem}: {sum(counts)}/8 | {status}' + (f' | {err}' if err else ''))
    (out/'column_geometry.json').write_text(json.dumps(records,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'panel_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    print(f'{len(files)} panels audited; no OCR or production writes. Review overlays: {out}')


if __name__=='__main__':main()
