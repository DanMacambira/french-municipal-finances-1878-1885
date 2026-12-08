#!/usr/bin/env python3
"""One entry point for the frozen municipal-finance OCR v3 pipeline.

Each named build is isolated. The default rebuild replays cached evidence, not
OCR requests. Fresh builds read approved panels and raw caches. Paid primary
and secondary submissions are separate explicit operations. No manual data
corrections, external numerical data, or matching-threshold tuning.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from ocr_common import BASE, EXP, YEARS, CORE, read_csv, write_csv, digest, core

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / 'config/ocr_pipeline.json'
PANEL = 'provisional_panel_v3.csv'
CANDIDATES = 'situation_financiere_commune_year_candidates.csv'


def load_config(path, root=ROOT):
    p = Path(path).expanduser().resolve()
    c = json.loads(p.read_text(encoding='utf-8'))
    required = {'department','years','dpi','ocr_model','reference_directory',
        'page_ranges','column_mappings','raw_pdf_directory','legacy_candidates',
        'legacy_seed','secondary_batch_limit','segmentation_workers'}
    if not isinstance(c, dict):
        raise ValueError('Pipeline config must be a JSON object')
    if set(c) != required:
        raise ValueError(f'Config fields missing or unknown: {required-set(c)} / {set(c)-required}')
    if not isinstance(c['department'],str) or not re.fullmatch(r'[0-9A-Z]{2,3}',c['department']):
        raise ValueError('department must be a quoted historical department code')
    for k in ('reference_directory','page_ranges','column_mappings','raw_pdf_directory','legacy_candidates','legacy_seed'):
        if not isinstance(c[k],str) or not c[k].strip(): raise ValueError(f'Invalid path: {k}')
    if c['years'] != list(YEARS):
        raise ValueError('Frozen v3 population regimes cover 1878-1885 only; no automatic regime fitting')
    for k in ('dpi','secondary_batch_limit','segmentation_workers'):
        if type(c[k]) is not int or c[k]<1: raise ValueError(f'Invalid positive integer: {k}')
    if c['dpi']!=200:
        raise ValueError('Frozen v3 geometry/segmentation protocol is configured for 200 dpi')
    if c['ocr_model'] != 'mistral-ocr-4-1':
        raise ValueError('Changing OCR model requires separate validation; frozen v3 model is mistral-ocr-4-1')
    return c


def path(root,c,k):
    return (root/Path(c[k]).expanduser()).resolve()


def get_run(root,name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',name):
        raise ValueError('Run/batch name must contain only letters, digits, underscores or hyphens')
    return root/EXP/'runs'/name


def put_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))


def assert_file(p):
    if not p.is_file(): raise FileNotFoundError(p)
    return p


def hashes(paths):
    return {str(p):digest(p) for p in sorted(set(paths))}


def mask_inventory(cache):
    return {p.name:digest(p) for p in sorted(cache.glob('*.json'))}


def validate_roster(mapping,c):
    rows=read_csv(mapping)
    if not rows or {r['dep'] for r in rows}!={c['department']} or {int(r['year']) for r in rows}!=set(YEARS):
        raise ValueError('Historical reference does not match configured department and years')
    from ocr_historical_reference import SOURCE_COLUMNS
    allowed=(set(SOURCE_COLUMNS)-{'cassini'})|{'cassini_id','year','source_file'}
    if set(rows[0])!=allowed:
        raise ValueError('Unexpected roster columns: only geographical identifiers/names allowed')


def check_seed(seed, candidates):
    rows=read_csv(seed)
    if not rows or {int(r['year']) for r in rows}!=set(YEARS):
        raise ValueError('Seed must contain all eight original panel years')
    if 'v3_origin' in rows[0] or any(r.get('validation_status')!='provisional_unverified' for r in rows):
        raise ValueError('Use original automated v2 seed, not a later or manually edited checkpoint')
    # The legacy panel is trusted as the prior automated output, not ground truth.
    # Verify that its source row IDs exist in the original candidate export.
    legacy=read_csv(candidates)
    owners={(int(r['year']),r['row_id']) for r in legacy}
    for r in rows:
        ids=json.loads(r.get('source_row_ids','') or '[]')
        if not ids or any((int(r['year']),rid) not in owners for rid in ids):
            raise ValueError(f'Seed provenance absent from legacy candidates: {r["year"]}:{r["cassini_id"]}')


def check_workspace(root,c):
    """Legacy workspaces have no marker; check any existing annual roster."""
    marker=root/BASE/'workspace.json'
    if marker.is_file() and read_json(marker)['department']!=c['department']:
        raise ValueError('Different department in this workspace; use a separate checkout')
    existing=root/EXP/'historical_mapping/commune_year_reference.csv'
    if existing.is_file(): validate_roster(existing,c)


def configure_primary(root,c):
    import situation_financiere as sf
    # Keep path config explicit without changing original module defaults.
    sf.ROOT=root; sf.INPUT=path(root,c,'raw_pdf_directory'); sf.DERIVED=root/BASE
    sf.SEGMENTED_IMAGES=sf.DERIVED/'table_panels'
    sf.RANGES=path(root,c,'page_ranges'); sf.MAPPINGS=path(root,c,'column_mappings')
    os.environ['COMMUNEMATCH_DEPARTMENT']=c['department']
    return sf


def primary_tasks(root,c):
    check_workspace(root,c)
    sf=configure_primary(root,c)
    assert_file(sf.RANGES)
    active,counts=sf.selected_panel_sources(c['years'],c['dpi'])
    from ocr_targeted_execute import valid_response
    todo=[]; cached=0; invalid=[]
    for (y,page,side,col),(pdf,img) in sorted(active.items()):
        target=root/BASE/'ocr/mistral/segmented'/str(y)/f'p{page:04d}_{side}_{col}.json'
        meta=dict(year=y,pdf_page=page,side=side,panel=col,source_pdf=pdf,
            image=str(img.relative_to(root)),image_sha256=digest(img),model=c['ocr_model'],segmentation_source='segmented')
        if target.exists():
            old=read_json(target)
            if any(old.get(k)!=v for k,v in meta.items()) or not valid_response(old.get('response')):
                invalid.append(str(target))
            else: cached+=1
        else: todo.append((img,target,meta))
    if invalid:
        raise ValueError('Existing incompatible cache(s), refusing any overwrite:\n'+'\n'.join(invalid))
    if not active or {k[0] for k in active}!=set(YEARS):
        raise ValueError('At least one accepted panel is required in each configured year')
    print(f'{len(active)} accepted panels, {cached} matching caches, {len(todo)} missing; {sum(t[3] for t in counts)} pending printed pages excluded.')
    return sf,todo


def primary(root,c,execute,limit):
    sf,todo=primary_tasks(root,c)
    if not execute:
        print('Plan only: no API calls.'); return
    if not todo: print('Nothing to submit.'); return
    if limit is None or limit<1 or len(todo)>limit:
        raise ValueError('Explicit --max-requests must cover all pending panel submissions; no calls made')
    if not os.environ.get('MISTRAL_API_KEY','').strip(): raise ValueError('Set MISTRAL_API_KEY')
    from ocr_targeted_execute import create_json, valid_response
    for img,target,meta in todo:
        if target.exists(): raise ValueError(f'Cache appeared after planning: {target}; rerun plan')
        if digest(img)!=meta['image_sha256']: raise ValueError(f'Image changed: {img}')
        response=sf.api_ocr(img,c['ocr_model'])
        if not valid_response(response): raise ValueError(f'Invalid OCR response for {img}')
        create_json(target,{**meta,'extracted_at_utc':datetime.now(timezone.utc).isoformat(),'response':response})
        print('Saved',target,flush=True)


def segment(root,c):
    # Existing stage-1/stage-2 files may contain approved crops. Never regenerate
    # them implicitly. Use a new department workspace for external validation.
    check_workspace(root,c)
    for y in YEARS:
        for stage in ('split_pages','table_panels'):
            if (root/BASE/stage/str(y)).exists():
                raise ValueError(f'Existing {stage}/{y}; refusing segmentation overwrite')
    sf=configure_primary(root,c)
    pdfs=sf.find_pdfs()
    if set(YEARS)-set(pdfs): raise ValueError('Missing annual PDFs')
    import pymupdf
    for y in YEARS:
        with pymupdf.open(pdfs[y]) as pdf: sf.valid_range(y,pdf)
    put_json(root/BASE/'workspace.json',{'department':c['department'],'years':c['years']})
    for y in YEARS:
        for script,extra in [('split_spreads.py',['--config',str(sf.RANGES),'--input-dir',str(sf.INPUT)]),('split_tables.py',[])]:
            subprocess.run([sys.executable,str(ROOT/'code'/script),'--year',str(y),'--dpi',str(c['dpi']),
                '--workers',str(c['segmentation_workers']),*extra],cwd=root,check=True)


def geometry(root,c,work,cache):
    import ocr_column_geometry_pilot as col1
    import ocr_column_geometry_pilot_v2 as col2
    import ocr_row_geometry_pilot_v3 as row
    import ocr_geometry_reconciliation_pilot as reconcile
    for y in YEARS:
        out1=work/'column_geometry'/str(y)
        out2=work/'column_geometry_v2'/str(y)
        out3=work/'row_geometry_v3'/str(y)
        args=['--root',str(root),'--year',str(y)]
        col1.main(args+['--dpi',str(c['dpi']),'--out',str(out1)])
        col2.main(args+['--baseline',str(out1/'column_geometry.json'),'--out',str(out2)])
        row.main(args+['--geometry',str(out2/'column_geometry.json'),'--out',str(out3)])
        reconcile.run(root,y,exp=work,masked_cache=cache,exclude_core_only=True)


def secondary_args(work,cache,out=None):
    return SimpleNamespace(panel=work/'repeated_name_matching'/PANEL,
        mapping=work/'historical_mapping/commune_year_reference.csv',
        longitudinal=work/'longitudinal_matching_recovered_pages',
        ordered=work/'ordered_matching_recovered_pages',queue=work/'targeted_review/panel_review_queue.csv',
        cache=cache,output=out or work/'secondary_reconciliation',allow_empty=True)


def after_longitudinal(work,cache,*,incomplete_diagnostics=False):
    import ocr_geographical_matching as geo
    import ocr_ordered_matching as ordered
    import ocr_repeated_name_matching as repeated
    import ocr_targeted_review_queue as review
    import ocr_secondary_reconciliation as secondary
    long=work/'longitudinal_matching_recovered_pages'
    geodir=work/'geographical_matching_recovered_pages'
    order=work/'ordered_matching_recovered_pages'
    mapping=work/'historical_mapping/commune_year_reference.csv'
    rep=work/'repeated_name_matching'
    geo.main(['--longitudinal',str(long),'--mapping',str(mapping),'--output',str(geodir),'--include-reserved'])
    ordered.main(['--longitudinal',str(long),'--geographical',str(geodir),'--mapping',str(mapping),'--output',str(order)])
    repeated.run(SimpleNamespace(longitudinal=long,ordered=order,mapping=mapping,output=rep))
    review.run(SimpleNamespace(experiment_dir=work,repeated=rep.name,longitudinal=long.name,
        ordered=order.name,output=work/'targeted_review',allow_incomplete_diagnostics=incomplete_diagnostics))
    secondary.run(secondary_args(work,cache))


def compare_panels(before,after,output):
    def index(p):
        rr=read_csv(p); out={(int(r['year']),r['cassini_id']):r for r in rr}
        if len(out)!=len(rr): raise ValueError(f'Duplicate panel keys: {p}')
        return out
    a,b=index(before),index(after)
    delta=[]
    for k in sorted(a.keys()|b.keys()):
        if a.get(k)==b.get(k): continue
        delta.append(dict(year=k[0],cassini_id=k[1],status='new_key' if k not in a else 'missing_key' if k not in b else 'changed_record',
            before_core=json.dumps(core(a[k])) if k in a else '',after_core=json.dumps(core(b[k])) if k in b else '',
            changed_fields=';'.join(sorted(x for x in set(a.get(k,{}))|set(b.get(k,{})) if a.get(k,{}).get(x)!=b.get(k,{}).get(x)))))
    write_csv(output/'checkpoint_delta.csv',delta,['year','cassini_id','status','before_core','after_core','changed_fields'])
    result=dict(reference=str(before),reference_rows=len(a),rebuilt_rows=len(b),new_keys=len(b.keys()-a.keys()),
        missing_keys=len(a.keys()-b.keys()),changed_common_keys=sum(a[k]!=b[k] for k in a.keys()&b.keys()),exact_record_equivalence=not delta)
    put_json(output/'checkpoint_comparison.json',result)
    print(json.dumps(result,indent=2))
    return result


def save_audit(root,work,cache):
    from ocr_final_recovery import audit
    rows,details,chains,summary=audit(root,exp=work,cache_dir=cache)
    out=work/'error_audit'
    write_csv(out/'panel_error_audit.csv',rows)
    write_csv(out/'record_flags.csv',details,['year','cassini_id','panel_id','flag','evidence'])
    write_csv(out/'suspected_row_shifts.csv',chains,['panel_id','year','pdf_page','side','panel','table','canton_id',
        'first_html_row','last_html_row','linked_conflicts','direction','original_ids','proposed_ids','status'])
    put_json(out/'summary.json',summary)
    return summary


def rebuild(root,c,name,mode,compare=None):
    check_workspace(root,c)
    if compare is not None: assert_file(compare)
    work=get_run(root,name); old=root/EXP; cache=old/'masked_cache'
    if work.exists(): raise ValueError(f'Run already exists: {work}; choose a new name (old checkpoints preserved)')
    if mode=='replay':
        seed=assert_file(path(root,c,'legacy_seed')); candidates=assert_file(path(root,c,'legacy_candidates'))
        mapping=assert_file(old/'historical_mapping/commune_year_reference.csv')
        validate_roster(mapping,c); check_seed(seed,candidates)
        for y in YEARS:
            for f in ('panel_audit.csv','baseline/row_audit.csv','baseline/municipal_candidates.csv','masked/municipal_candidates.csv'):
                assert_file(old/'geometry_ocr_audit'/str(y)/f)
        # A core-only pass must not enter the early matching stage. Reject a
        # historical audit regenerated after secondary OCR if it contains those rows.
        for p in sorted(cache.glob('*.json')):
            d=read_json(p)
            if d.get('mask_scope')!='core_only': continue
            y,page,side,col=int(d['year']),int(d['pdf_page']),d['side'],d['panel']
            audit=read_csv(old/'geometry_ocr_audit'/str(y)/'masked/municipal_candidates.csv')
            if any((int(r['pdf_page']),r['side'],r['panel'])==(page,side,col) for r in audit):
                raise ValueError(f'Frozen audit includes core-only secondary rows ({p.name}); use fresh geometry in an isolated run instead')
    elif mode=='fresh':
        sf,todo=primary_tasks(root,c)
        assert_file(sf.MAPPINGS)
        if todo: raise ValueError('Missing primary caches; use primary plan/execute first')
        refdir=path(root,c,'reference_directory')
        for y in YEARS:
            if not any((refdir/f'COG_COMMUNES_{y}{ext}').is_file() for ext in ('.dta','.txt')):
                raise FileNotFoundError(f'Missing annual geography for {y}: {refdir}')
    else: raise ValueError('Unknown build mode')
    # Do not silently reuse a partial run. Completion metadata is written last.
    work.mkdir(parents=True)
    start_masks=mask_inventory(cache)
    print(f'Building {name} ({mode}); no OCR requests.',flush=True)
    if mode=='replay':
        shutil.copytree(old/'geometry_ocr_audit',work/'geometry_ocr_audit')
        shutil.copytree(old/'historical_mapping',work/'historical_mapping')
        # Reconstruct the seed from the original OCR candidate export; never
        # treat a manually modified checkpoint as a source of numeric values.
        import postprocess_communes as post
        original_seed=seed
        post.run(root,candidates,work/'legacy_seed')
        seed=work/'legacy_seed/provisional_panel.csv'
        if not compare_panels(original_seed,seed,work/'seed_comparison')['exact_record_equivalence']:
            raise ValueError('Legacy seed does not reproduce from candidate export; inspect seed_comparison, or use fresh mode')
        geom_exp=old
    else:
        import ocr_historical_reference as hist
        import postprocess_communes as post
        hist.main(['--reference-dir',str(refdir),'--output-dir',str(work/'historical_mapping'),
            '--department',c['department'],'--year',*map(str,YEARS)])
        mapping=work/'historical_mapping/commune_year_reference.csv'; validate_roster(mapping,c)
        sf.build(SimpleNamespace(years=c['years'],dpi=c['dpi'],no_match=False,min_confidence=.75,output=work/'legacy_candidates'))
        candidates=work/'legacy_candidates'/CANDIDATES
        post.run(root,candidates,work/'legacy_seed')
        seed=work/'legacy_seed/provisional_panel.csv'; check_seed(seed,candidates)
        geometry(root,c,work,cache); geom_exp=work
    import ocr_core_recovery as recover
    import ocr_longitudinal_matching_pilot as longitudinal
    recover.run(work/'geometry_ocr_audit',work/'core_recovery',YEARS)
    # Legacy exploratory mask CSV is an optional additional input, only for
    # replaying the old experimental checkpoint. Never use a previous final panel.
    legacy_mask=old/'masked/municipal_candidates.csv' if mode=='replay' else work/'no_legacy_pilot.csv'
    longitudinal.run(SimpleNamespace(panel=seed,candidates=candidates,reconciliation=work/'geometry_ocr_audit',
        recovery=work/'core_recovery/recovered_core_candidates.csv',masked=legacy_mask,
        output=work/'longitudinal_matching_recovered_pages',year=list(YEARS),include_reserved=True))
    after_longitudinal(work,cache)
    summary=save_audit(root,work,cache)
    if start_masks!=mask_inventory(cache): raise ValueError('Secondary cache changed during rebuild; rerun in a new directory')
    final=work/'secondary_reconciliation'/PANEL
    if compare is not None: compare_panels(assert_file(compare),final,work)
    code_files=list((ROOT/'code').glob('*.py'))
    evidence=[seed,candidates,work/'historical_mapping/commune_year_reference.csv',
        *[p for p in (work/'geometry_ocr_audit').rglob('*.csv')],*code_files]
    if legacy_mask.is_file(): evidence.append(legacy_mask)
    if mode=='replay': evidence.append(original_seed)
    if mode=='fresh':
        evidence.extend([sf.RANGES,sf.MAPPINGS])
        evidence.extend(root.joinpath(BASE,'ocr/mistral/segmented').rglob('*.json'))
        for y in YEARS:
            evidence.append(root/BASE/'table_panels'/str(y)/'table_split_review.csv')
            evidence.append(next(p for p in (refdir/f'COG_COMMUNES_{y}.dta',refdir/f'COG_COMMUNES_{y}.txt') if p.is_file()))
        from commune_matcher import reference_path
        evidence.append(reference_path())
    put_json(work/'pipeline_manifest.json',dict(status='complete',mode=mode,config=c,geometry_directory=str(geom_exp),
        input_sha256=hashes(evidence),secondary_cache_sha256=start_masks,output_sha256=digest(final),
        output=str(final),summary=summary,manual_data_corrections=False,ocr_submissions=0))
    print(json.dumps(summary,indent=2)); print('Final provisional panel:',final)
    return work


def batch(root,c,args):
    check_workspace(root,c)
    work=get_run(root,args.name); cache=root/EXP/'masked_cache'
    manifest=read_json(work/'pipeline_manifest.json')
    if manifest['status']!='complete' or manifest['config']!=c:
        raise ValueError('Run incomplete or configuration changed; rebuild')
    for p, sha in manifest['input_sha256'].items():
        if not Path(p).is_file() or digest(p)!=sha:
            raise ValueError(f'Build input or code changed: {p}; rebuild before starting another batch')
    if digest(work/'secondary_reconciliation'/PANEL)!=manifest['output_sha256']:
        raise ValueError('Completed panel changed; rebuild')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',args.batch): raise ValueError('Invalid batch name')
    out=work/'batches'/args.batch
    limit=args.max_requests if args.max_requests is not None else c['secondary_batch_limit']
    if limit<1: raise ValueError('Positive submission cap required')
    from ocr_final_recovery import prepare,finish
    if args.command=='prepare-secondary':
        if manifest['secondary_cache_sha256']!=mask_inventory(cache):
            raise ValueError('Secondary cache changed since run; rebuild first')
        prepare(root,out,limit,exp=work,cache_dir=cache,geometry_exp=Path(manifest['geometry_directory']),strategy=args.strategy)
    else:
        # Extra caches from a concurrent unrelated batch would change the
        # result. Existing completed tasks in this batch are allowed on resume.
        meta=read_json(out/'audit_metadata.json'); records=read_json(out/'mask_manifest.json')
        allowed=set(meta['existing_cache_hashes'])|{r['panel_id']+'.json' for r in records}
        if set(mask_inventory(cache))-allowed: raise ValueError('Unrelated new secondary cache; rebuild before reconciling')
        finish(root,out,args.execute,limit,exp=work,cache_dir=cache)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=CONFIG)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('segment',help='Fresh segmentation only; refuses existing output')
    primary_parser=sub.add_parser('primary',help='Plan primary OCR; --execute is explicitly paid')
    primary_parser.add_argument('--execute',action='store_true'); primary_parser.add_argument('--max-requests',type=int)
    approve=sub.add_parser('approve-segmentation',help='Optional hash-checked approval of image crops, never data')
    approve.add_argument('--apply',action='store_true')
    r=sub.add_parser('rebuild',help='Offline reconstruction into a new isolated run')
    r.add_argument('--name',required=True); r.add_argument('--mode',choices=['replay','fresh'],default='replay')
    r.add_argument('--compare',type=Path,help='Optional existing checkpoint for full record comparison')
    for cmd in ('prepare-secondary','finish-secondary'):
        q=sub.add_parser(cmd); q.add_argument('--name',required=True); q.add_argument('--batch',default='batch_01')
        q.add_argument('--max-requests',type=int)
        if cmd=='prepare-secondary': q.add_argument('--strategy',choices=['gaps','errors'],default='errors')
        else: q.add_argument('--execute',action='store_true',help='Authorize paid OCR after mask review; otherwise cached-only')
    args=p.parse_args(argv); root=ROOT; c=load_config(args.config,root)
    if args.command=='segment': segment(root,c)
    elif args.command=='primary': primary(root,c,args.execute,args.max_requests)
    elif args.command=='approve-segmentation':
        check_workspace(root,c)
        from ocr_recover_reviewed_pages import read_approvals,plan,apply
        approvals=read_approvals(root/'config/segmentation_approvals'/f'{c["department"]}.csv')
        if {r['department'] for r in approvals}!={c['department']}: raise ValueError('Wrong department in segmentation approvals')
        base,reports,tasks=plan(root,approvals)
        print(f'{len(tasks)} hash-checked crops; no OCR requests')
        if args.apply: apply(root,base,reports,tasks)
    elif args.command=='rebuild': rebuild(root,c,args.name,args.mode,args.compare.resolve() if args.compare else None)
    else: batch(root,c,args)


if __name__=='__main__': main()
