"""Offline safety and orchestration tests for the frozen pipeline entry point."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import ocr_pipeline as pipeline
from ocr_common import BASE, EXP, YEARS, CORE, digest, read_csv, write_csv
from ocr_historical_reference import SOURCE_COLUMNS


@pytest.fixture
def config():
    return pipeline.load_config(pipeline.CONFIG)


def test_configuration_rejects_out_of_scope_settings(tmp_path, config):
    path = tmp_path / 'config.json'
    for key, value in [('dpi', 300), ('years', [1882]), ('ocr_model', 'other'),
                       ('department', 62), ('secondary_batch_limit', 0), ('page_ranges', '')]:
        path.write_text(json.dumps({**config, key: value}))
        with pytest.raises(ValueError):
            pipeline.load_config(path)
    path.write_text(json.dumps({**config, 'department': '59'}))
    assert pipeline.load_config(path)['department'] == '59'


def test_run_path_isolated(tmp_path):
    assert pipeline.get_run(tmp_path, 'new_run') == tmp_path / EXP / 'runs/new_run'
    for name in ['../old', '/tmp/other', '', 'foo/bar']:
        with pytest.raises(ValueError):
            pipeline.get_run(tmp_path, name)


def test_workspace_rejects_mixed_departments(tmp_path, config):
    pipeline.put_json(tmp_path / BASE / 'workspace.json', {'department': '59'})
    with pytest.raises(ValueError, match='Different department'):
        pipeline.check_workspace(tmp_path, config)


def test_geographical_roster_cannot_import_population(tmp_path, config):
    fields = ['year', 'cassini_id', 'source_file', *[c for c in SOURCE_COLUMNS if c != 'cassini']]
    path = tmp_path / 'roster.csv'
    rows = [dict.fromkeys(fields, '') | {'year': y, 'cassini_id': '1', 'dep': '62'} for y in YEARS]
    write_csv(path, rows, fields)
    pipeline.validate_roster(path, config)
    write_csv(path, [dict(r, population=10) for r in rows])
    with pytest.raises(ValueError, match='only geographical'):
        pipeline.validate_roster(path, config)


def test_seed_requires_original_provenance(tmp_path):
    seed = tmp_path / 'seed.csv'
    candidates = tmp_path / 'candidates.csv'
    rows = [{'year': y, 'cassini_id': '1', 'source_row_ids': json.dumps([str(y)]),
             'validation_status': 'provisional_unverified'} for y in YEARS]
    write_csv(seed, rows)
    write_csv(candidates, [{'year': y, 'row_id': str(y)} for y in YEARS])
    pipeline.check_seed(seed, candidates)
    write_csv(seed, [dict(r, v3_origin='manual') for r in rows])
    with pytest.raises(ValueError, match='original automated'):
        pipeline.check_seed(seed, candidates)
    write_csv(seed, rows)
    write_csv(candidates, [{'year': y, 'row_id': str(y)} for y in YEARS[:-1]])
    with pytest.raises(ValueError, match='provenance absent'):
        pipeline.check_seed(seed, candidates)


def test_full_record_comparison_includes_provenance(tmp_path):
    a, b = tmp_path / 'a.csv', tmp_path / 'b.csv'
    row = {'year': 1880, 'cassini_id': '1', **dict.fromkeys(CORE, '5'), 'source_row_ids': '["a"]'}
    write_csv(a, [row])
    write_csv(b, [row])
    assert pipeline.compare_panels(a,b,tmp_path)['exact_record_equivalence']
    write_csv(b, [dict(row, source_row_ids='["b"]')])
    result = pipeline.compare_panels(a,b,tmp_path)
    assert result['changed_common_keys'] == 1 and not result['exact_record_equivalence']
    assert read_csv(tmp_path/'checkpoint_delta.csv')[0]['changed_fields'] == 'source_row_ids'
    write_csv(b,[row,row])
    with pytest.raises(ValueError,match='Duplicate'):
        pipeline.compare_panels(a,b,tmp_path)


@pytest.fixture
def fake_primary(tmp_path, monkeypatch, config):
    """Use small dummy image files; never touch an external OCR service."""
    ranges = tmp_path / 'ranges.json'
    ranges.write_text('{}')
    active = {}
    for y in YEARS:
        image = tmp_path / BASE / 'table_panels' / str(y) / 'accepted' / 'p0001_single_col1_200dpi.png'
        image.parent.mkdir(parents=True)
        image.write_bytes(str(y).encode())
        active[y,1,'single','col1'] = (f'{y}.pdf', image)
    calls = []
    def api(image, model):
        calls.append((image,model))
        return {'model':model,'pages':[{'markdown':'synthetic test response'}]}
    sf = SimpleNamespace(RANGES=ranges, selected_panel_sources=lambda *a: (active,[(y,1,1,0) for y in YEARS]), api_ocr=api)
    monkeypatch.setattr(pipeline,'configure_primary',lambda root,c:sf)
    monkeypatch.setenv('MISTRAL_API_KEY','fake-offline-test-key')
    return calls, active


def test_primary_plan_and_cap_do_not_call_api(tmp_path, config, fake_primary):
    calls, _ = fake_primary
    pipeline.primary(tmp_path,config,False,None)
    assert not calls
    with pytest.raises(ValueError,match='--max-requests'):
        pipeline.primary(tmp_path,config,True,7)
    assert not calls
    assert not list(tmp_path.rglob('p0001_single_col1.json'))


def test_primary_cache_is_reused_and_hash_checked(tmp_path,config,fake_primary):
    calls, active = fake_primary
    pipeline.primary(tmp_path,config,True,8)
    assert len(calls)==8
    caches = sorted(tmp_path.rglob('p0001_single_col1.json'))
    before = {p:digest(p) for p in caches}
    pipeline.primary(tmp_path,config,True,8)
    assert len(calls)==8 and before=={p:digest(p) for p in caches}
    active[1878,1,'single','col1'][1].write_bytes(b'changed source')
    with pytest.raises(ValueError,match='incompatible cache'):
        pipeline.primary(tmp_path,config,True,8)
    assert len(calls)==8 and before=={p:digest(p) for p in caches}


def test_rebuild_refuses_existing_or_incomplete_inputs(tmp_path,config):
    work=pipeline.get_run(tmp_path,'existing')
    work.mkdir(parents=True)
    with pytest.raises(ValueError,match='Run already exists'):
        pipeline.rebuild(tmp_path,config,'existing','replay')
    with pytest.raises(FileNotFoundError):
        pipeline.rebuild(tmp_path,config,'new','replay')
    assert not pipeline.get_run(tmp_path,'new').exists()
