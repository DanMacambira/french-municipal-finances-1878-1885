#!/usr/bin/env python3
"""Second-pass internal-column geometry audit (no OCR, no image modification).

Requires ocr_column_geometry_pilot.py, split_tables.py, segmentation_runtime.py
and their existing dependencies. Run v1 first; then:
  .venv/bin/python code/ocr_column_geometry_pilot_v2.py --year 1882

Only missing paths are reconsidered. Priors restrict local searches, never
stand in for a missing printed rule. Review proposals are not automatic approvals.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import ocr_column_geometry_pilot as orig


def group(stem):
    m=re.search(r'_(left|right|single)_(col[12])_',stem)
    return '_'.join(m.groups()) if m else None


def prior_for(records,panel):
    peers=[r for r in records if r['panel']!=panel and group(r['panel'])==group(panel) and 'seed_x_fractions' in r and r.get('status') in ('review_proposed_geometry','partial_rule_trace')]
    if len(peers)<3: return None,len(peers)
    arr=np.array([r['seed_x_fractions'] for r in peers])
    med=np.median(arr,axis=0)
    return med,len(peers)


def fallback_band_layout(centers,bands,prior):
    # candidate affine map from two locally observed core rule positions; require core support
    opts=[]
    for k,(cy,band) in enumerate(zip(centers,bands)):
        if cy>.50 or len(band)<4:continue
        pos=np.array([p[0] for p in band]);strength=np.array([p[1] for p in band])
        shifts=np.arange(-.055,.056,.005)
        scales=np.arange(.87,1.14,.025)
        for scale in scales:
            for shift in shifts:
                pred=prior[0]+shift+scale*(prior-prior[0])
                # radius based on adjacent spacings; each local peak assigned to closest predicted boundary
                sp=np.r_[np.diff(pred)[0],np.diff(pred)]
                sp=np.minimum(sp,np.r_[np.diff(pred),np.diff(pred)[-1]])
                near=np.argmin(abs(pos[:,None]-pred[None,:]),axis=0)
                dist=abs(pos[near]-pred)
                valid=dist<=np.minimum(.022,.31*sp)
                if valid[:4].sum()<4 or valid.sum()<5 or len(set(near[valid]))!=valid.sum():continue
                matched=pos[near].copy();matched[~valid]=np.nan
                # Require confirmation nearby, not just one strip.
                neighbor=0
                for jj in (k-2,k-1,k+1,k+2):
                    if 0<=jj<len(bands):
                        neighbor=max(neighbor,sum(any(abs(px-matched[i])<.018 for px,_ in bands[jj]) for i in np.flatnonzero(valid)))
                if neighbor<4:continue
                score=float(.10*valid.sum()+.05*neighbor+.35*np.mean(strength[near[valid]])-5*np.mean(dist[valid])-.25*abs(scale-1)-.5*abs(shift)-.08*cy)
                opts.append((score,k,pred,matched))
    if not opts:return None
    opts.sort(key=lambda t:t[0],reverse=True)
    top=opts[0]
    for other in opts[1:]:
        if other[0]<top[0]-.055: break
        if np.max(abs(other[2][:4]-top[2][:4]))>.025:return None
    return top


def recover_paths(gray, record, records):
    centers,bands=orig.rule_bands(gray)
    paths=record.get('paths',{})
    initial=[orig.CutPath(**{**v,'coefficients':tuple(v['coefficients']),'active_y_range':tuple(v['active_y_range'])}) if (v:=paths.get(label)) else None for label in orig.LABELS]
    y=2*centers-1
    if 'seed_x_fractions' in record and record['status']=='partial_rule_trace':
        prior=np.array(record['seed_x_fractions'])
        k=int(np.argmin(abs(centers-record['seed_y_fraction'])))
        seed=prior
        observed=prior.copy()
    else:
        prior,n=prior_for(records,record['panel'])
        if prior is None:return initial,[],None
        opt=fallback_band_layout(centers,bands,prior)
        if opt is None:return initial,[],None
        _,k,seed,observed=opt
    # local drift from existing fits relative to seed position; use interpolation across column positions
    found=list(initial)
    sample_list=[]
    for i, label in enumerate(orig.LABELS):
        if found[i] is not None:continue
        spacing=min(np.diff(seed)[max(0,i-1):min(7,i+1)])
        radius=min(.020,.30*spacing)
        pred=np.full(len(y),observed[i] if np.isfinite(observed[i]) else seed[i])
        anchors=[j for j in range(len(initial)) if initial[j] is not None]
        if anchors:
            j=min(anchors,key=lambda j:abs(j-i))
            path=initial[j]
            y0=y[k]
            pred+=np.polyval(path.coefficients,np.clip(y,*path.active_y_range))-np.polyval(path.coefficients,np.clip(y0,*path.active_y_range))
        # seed only when there is actual local support; use multiple track attempts, prefer larger valid support.
        fits=[]
        for j in range(len(bands)):
            if abs(j-k)>14:continue
            local=[(s*np.exp(-.5*((q-pred[j])/max(.004,radius*.65))**2),q,s) for q,s in bands[j] if abs(q-pred[j])<=radius]
            if not local:continue
            local.sort(reverse=True)
            score,q,s=local[0]
            if score<.075:continue
            yy,xx=orig.track_rule(centers,bands,j,q,spacing,s)
            try: path=orig.fit_rule(yy,xx)
            except ValueError: continue
            active=(y>=path.active_y_range[0])&(y<=path.active_y_range[1])
            pred_fit=np.polyval(path.coefficients,y[active])
            if not active.any() or np.max(abs(pred_fit-pred[active]))>max(radius,.021):continue
            # fit must be consistent with identified neighboring rules
            safe=True
            for jj,other in enumerate(found):
                if other is None or jj==i:continue
                overlap=active&(y>=other.active_y_range[0])&(y<=other.active_y_range[1])
                if overlap.any() and np.min((np.polyval(path.coefficients,y[overlap])-np.polyval(other.coefficients,y[overlap]))*np.sign(i-jj))<.018:
                    safe=False;break
            if not safe:continue
            fits.append((path.sample_count-250*path.residual_fraction,path,yy,xx))
        if not fits:continue
        fits.sort(key=lambda x:x[0],reverse=True)
        a, path,yy,xx=fits[0]
        if any(b>=a-1.0 and abs(np.polyval(p.coefficients,0)-np.polyval(path.coefficients,0))>.012 for b,p,_,_ in fits[1:]):continue
        found[i]=path
        sample_list.append({'label':label,'points':[[float(a),float(b)] for a,b in zip(yy,xx)]})
    if not paths and sum(p is not None for p in found[:4])<4:return initial,[],None
    return found,sample_list,(float(centers[k]),seed)



def work_image(im):
    h0, w0 = im.shape
    h = orig.WORK_HEIGHT
    w = round(w0*h/h0)
    return cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA if h0>h else cv2.INTER_CUBIC)


def common_support(paths, labels):
    selected = [paths.get(k) for k in labels]
    if any(p is None or p.get("active_y_range") is None for p in selected):
        return None
    lo = max(p["active_y_range"][0] for p in selected)
    hi = min(p["active_y_range"][1] for p in selected)
    if lo >= hi:
        return None
    return [(lo+1)/2, (hi+1)/2]


def noncrossing(paths):
    y = np.linspace(-1,1,300)
    indexed = [(i,paths.get(label)) for i,label in enumerate(orig.LABELS)]
    for i, a in indexed:
        if not a:
            continue
        for j, b in indexed:
            if j <= i or not b:
                continue
            valid = ((y>=a["active_y_range"][0]) & (y<=a["active_y_range"][1])
                     & (y>=b["active_y_range"][0]) & (y<=b["active_y_range"][1]))
            if valid.any() and np.min(np.polyval(b["coefficients"],y[valid])
                                      -np.polyval(a["coefficients"],y[valid]))<.018:
                return False
    return True


def draw_review(gray, record):
    h,w=gray.shape
    out=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    recovered=set(record.get("recovered_rules",[]))
    for label, path in record.get("paths",{}).items():
        if not path:
            continue
        color=(0,140,245) if label in recovered else (35,155,35)
        if label in ("extraordinary_left","charity_left"):
            color=(0,80,240) if label in recovered else (40,40,220)
        y=np.arange(h)
        u=2*(y+.5)/h-1
        lo,hi=path["active_y_range"]
        ok=(u>=lo)&(u<=hi)
        x=np.rint(np.polyval(path["coefficients"],u[ok])*w).astype(np.int32)
        coords=np.column_stack([x,y[ok]]).astype(np.int32)
        if len(coords)>1:
            cv2.polylines(out,[coords],False,color,2)
        for sample in record.get("samples",[]):
            if sample["label"]==label:
                for yy,xx in sample["points"]:
                    cv2.circle(out,(round(xx*w),round((yy+1)*h/2)),2,color,-1)
    cv2.rectangle(out,(0,0),(w,25),(255,255,255),-1)
    cv2.putText(out,record["status"],(5,17),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA)
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--year",type=int,default=1882)
    parser.add_argument("--baseline",type=Path,help="v1 column_geometry.json")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args(argv)
    base=args.root.resolve()/"derived/situation_financiere/experiment_ocr_v3"
    baseline=(args.baseline or base/"column_geometry"/str(args.year)/"column_geometry.json").resolve()
    out=(args.out or base/"column_geometry_v2"/str(args.year)).resolve()
    if out==baseline.parent or (out/"column_geometry.json").resolve()==baseline:
        parser.error("Use a separate output directory.")
    protected=args.root.resolve()/"derived/situation_financiere"
    for folder in ("table_panels","split_pages","ocr","output","econometric_export_v2"):
        p=protected/folder
        if out==p or p in out.parents:
            parser.error("Do not write experiment outputs into production folders.")
    old=json.loads(baseline.read_text(encoding="utf-8"))
    if not old or len({r["panel"] for r in old})!=len(old):
        parser.error("Empty or duplicate panel manifest.")
    out.mkdir(parents=True,exist_ok=True)
    records=[]; rows=[]
    for previous in old:
        r=copy.deepcopy(previous)
        r["baseline_status"]=previous["status"]
        r["baseline_fitted_rules"]=sum(bool(v) for v in previous.get("paths",{}).values())
        r["recovered_rules"]=[]
        r["review_required"]=True
        p=Path(previous["image"])
        preview=out/f'{r["panel"]}_rules.png'
        preview.unlink(missing_ok=True)
        im=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) if p.is_file() else None
        if (im is None or not previous.get("image_sha256")
                or hashlib.sha256(p.read_bytes()).hexdigest()!=previous["image_sha256"]):
            r["status"]="source_missing_or_changed"
            r["error"]="Missing source or SHA-256 mismatch; rerun v1 for the exact source."
            r["paths"]={}
        else:
            gray=work_image(im)
            if previous["status"] in {"partial_rule_trace","needs_review"}:
                prior, n=prior_for(old,r["panel"])
                r["prior_peer_count"]=n
                try:
                    paths, samples, seed=recover_paths(gray,previous,old)
                    for i,label in enumerate(orig.LABELS):
                        if paths[i] is not None and not previous.get("paths",{}).get(label):
                            r.setdefault("paths",{})[label]=asdict(replace(paths[i],reason="fallback_local_rule_trace"))
                            r["recovered_rules"].append(label)
                    if r["recovered_rules"]:
                        r["samples"]=[s for s in r.get("samples",[]) if s["label"] not in r["recovered_rules"]]+samples
                        r["fallback_search_positions"]=seed[1].tolist() if seed else None
                        r.pop("error",None)
                except (ValueError,cv2.error) as exc:
                    r["fallback_error"]=str(exc)
            paths=r.get("paths",{})
            count=sum(bool(v) for v in paths.values())
            if not noncrossing(paths):
                r["status"]="crossing_or_too_close"
            elif previous["status"]=="crossing_or_too_close":
                r["status"]="crossing_or_too_close"
            elif count==8:
                r["status"]="review_proposed_geometry"
            elif count:
                r["status"]="partial_rule_trace"
            else:
                r["status"]="needs_review"
            if not cv2.imwrite(str(preview),draw_review(gray,r)):
                raise OSError(f"Cannot write {preview}")
        paths=r.get("paths",{})
        if r["status"] in {"review_proposed_geometry","partial_rule_trace"}:
            core=common_support(paths,("population_left","area_left","annual_revenue_left"))
            tax=common_support(paths,("extraordinary_left","charity_left"))
        else:
            core=tax=None
        r["core_common_supported_y_fraction"]=core
        r["tax_common_supported_y_fraction"]=tax
        # These are spans of mutually supported fits, not proof of body coverage
        # or of the semantic correctness of a rule. No mask is written.
        row={
            "panel":r["panel"],"baseline_status":r["baseline_status"],
            "status":r["status"],"baseline_fitted_rules":r["baseline_fitted_rules"],
            "fitted_rules":sum(bool(v) for v in paths.values()),
            "recovered_rules":";".join(r["recovered_rules"]),
            "core_boundaries_available":int(core is not None),
            "core_supported_span":round(core[1]-core[0],4) if core else "",
            "tax_mask_boundaries_available":int(tax is not None),
            "tax_supported_span":round(tax[1]-tax[0],4) if tax else "",
            "error":r.get("error",r.get("fallback_error","")),
        }
        records.append(r);rows.append(row)
        print(f'{row["panel"]}: {row["baseline_fitted_rules"]} -> {row["fitted_rules"]}/8 | {row["status"]}')
    (out/"column_geometry.json").write_text(json.dumps(records,indent=2,allow_nan=False),encoding="utf-8")
    with (out/"panel_summary.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f'{len(rows)} panels | {sum(r["status"]=="review_proposed_geometry" for r in rows)} complete proposals | no OCR.')
    print(f"Review results: {out}")

if __name__=="__main__":
    main()
