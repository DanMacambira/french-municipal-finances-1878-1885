# Frozen v3 OCR pipeline

The supported entry point is `code/ocr_pipeline.py`. It orchestrates the original
segmentation, OCR, geometry, parsing, matching, recovery and audit modules; it
does not substitute a new estimator. `config/ocr_pipeline.json` holds the run
settings and points to the existing, distinct page-range and column-layout
schemas. All generated files remain gitignored. No manually transcribed
observations or manually assigned commune IDs are used. Annual TRF-GIS data
provide names, historical identifiers, cantons and the roster only. All five
core numerical variables come from BNF OCR. Extraordinary-tax extraction tools
remain available, but are not part of the v3 core-panel recovery.

## Existing Pas-de-Calais workspace: reproduce without paid OCR

Run from the repository root with the existing virtual environment.

```sh
.venv/bin/python -m pytest -q tests/
EXP=derived/situation_financiere/experiment_ocr_v3
.venv/bin/python code/ocr_pipeline.py rebuild --name v3-replay --mode replay \
    --compare "$EXP/final_recovery/batch_01/reconciled/provisional_panel_v3.csv"
```

This uses the original candidate export and rebuilds the v2 seed, verifying it
against the archived original seed. It reuses the frozen geometry audit and
annual geographical roster, recomputes core recovery and all matching stages,
and reconciles every existing core-only secondary cache. It never uses the
previous final panel as matching input. The old exploratory `masked/municipal_candidates.csv`
is read if present, only in replay mode. If an earlier geometry audit already
includes a targeted core-only OCR response, the replay stops: that response
must enter only through the late secondary stage.

The named output directory is:

```
derived/situation_financiere/experiment_ocr_v3/runs/v3-replay/
```

- `secondary_reconciliation/provisional_panel_v3.csv`: final provisional panel.
- `secondary_reconciliation/coverage_summary.csv`: geographical coverage.
- `error_audit/`: numerical and identity warnings, suspected row shifts.
- `checkpoint_comparison.json` and `checkpoint_delta.csv`: exact full-record
  comparison to `--compare`, including values, identities and provenance.
- `seed_comparison/`: comparison of regenerated and original v2 seed.
- `pipeline_manifest.json`: config, input/cache/output hashes and completion status.

Expected checkpoint **if all original inputs and eleven secondary caches are
identical**: 6,716 records, of which 6,697 belong to the 7,231 annual historical
keys (92.62% geographical coverage). A different result is a regression to
investigate, not a reason to loosen matching thresholds. Never publish this as
validated numerical data. The final eight raw API responses were unavailable
in the refactoring test environment; the local comparison is essential.

The replay uses the paths named in `config/ocr_pipeline.json` for the original
candidate export and seed. If these were overwritten, restore the original
inputs or use fresh mode; do not silently substitute the later final panel.
Every build gets a new name. Incomplete runs have no completed manifest and
must not be treated as final. Choose another name after a failed run.

## Fresh departmental build

Use a separate checkout/workspace per department; current cache names contain
year/page/side/panel, not department. Set the department code, verified annual
PDF page ranges and appropriate reviewed column mappings in the central config.
Do not reuse the Pas-de-Calais ranges or review approvals for another department.
The frozen protocol currently covers 1878-1885, 200 dpi and `mistral-ocr-4-1`.
The annual TRF-GIS files `COG_COMMUNES_<year>.dta` or `.txt` must exist in the
configured reference directory. The pre-existing external `communematch` Python
package and `COMMUNES_ref_v1.xlsx` geographical name/identifier workbook must
also be available (see `README_COMMUNE_MATCHING.md`, `COMMUNEMATCH_SOURCE`,
`COMMUNES_REF_PATH`). No external numerical data enter the panel.

```sh
.venv/bin/python code/ocr_pipeline.py --config config/ocr_pipeline.json segment
.venv/bin/python code/ocr_pipeline.py primary
```

Segmentation is local, with existing outputs protected. Inspect pending printed
page crops. Optional hash-pinned approvals are **image-only** and do not assign
any data or commune identities. `approve-segmentation` is plan-only unless
`--apply` is passed, and never submits OCR. The existing approvals file is
specific to the original Pas-de-Calais scans. The primary plan reports accepted
panels, cache hits, and uncached panels, including pending pages excluded.

Only after reviewing the plan, explicitly authorise a paid primary run with the
reported maximum number of pending panels (replace `N` with the count):

```sh
.venv/bin/python code/ocr_pipeline.py primary --execute --max-requests N
.venv/bin/python code/ocr_pipeline.py rebuild --name fresh-01 --mode fresh
```

`primary` is dry-run by default; a cap lower than the number of pending panels
refuses all calls. Both OCR execution paths use the existing retry behaviour,
so the cap counts distinct panel submissions, not every HTTP retry. Matching
caches are reused and incompatible caches are rejected, never overwritten.

`fresh` reconstructs all local geometry, the seed and matching stages from
approved images and primary caches; it makes no paid calls. It may legitimately
differ from the experimental replay because the original seed predated the
recovered-page primary caches. Fresh end-to-end equivalence and external
validity are not yet established. Do not tune on the new department merely to
raise the coverage figure.

## Optional targeted secondary OCR

Not necessary to reproduce the completed Pas-de-Calais batch. For a new
workspace, prepare masks from the completed named run, using geometry gaps
first or the error-based priority ranking. Preparation is offline. For example:

```sh
.venv/bin/python code/ocr_pipeline.py prepare-secondary \
    --name fresh-01 --batch gaps --strategy gaps --max-requests 3
```

Inspect masks and overlays under `runs/fresh-01/batches/gaps/`. Approve a paid
submission explicitly only after inspecting them:

```sh
.venv/bin/python code/ocr_pipeline.py finish-secondary \
    --name fresh-01 --batch gaps --execute --max-requests 3
.venv/bin/python code/ocr_pipeline.py rebuild --name fresh-02 --mode fresh
```

`finish-secondary` without `--execute` reconciles only if every batch cache is
already available. It writes the resulting panel into the batch's `reconciled/`
subdirectory, not over the original named run. `rebuild` refreshes all audits
before another batch. `--strategy errors` with a default cap of eight is the
subsequent error-based secondary selection. No automatic third pass, no forced
identity matching, and no existing primary value overwritten. Conflicts may
remain unresolved; report them alongside completeness.

## Consolidation and validation

Only the unused `ocr_structure_pilot.py` and `ocr_row_geometry_pilot_v2.py`
are removed. `ocr_column_geometry_pilot.py` is still a dependency of its v2
successor. Historical specialist CLIs and older docs are retained for diagnosis;
use the entry point above for new v3 runs. Common parsing, field conventions,
CSV/hash utilities and matching helpers are shared where semantically identical.
Different numeric grammar rules are intentionally kept separate. The schema
files have not been merged, since they encode different source properties.

The original test suite passed (91 tests); nine new tests cover config, workspace
isolation, provenance, roster scope, comparisons, explicit caps and cache
immutability. Refactored matching stages were run on archived inputs: geographical
6,421, ordered 6,438, repeated-name 6,630, first secondary batch 6,707 records;
all common records, IDs, numeric values and provenance fields matched exactly.
The available archived diagnostics were incomplete and only the first three raw
core-only responses were present, so the complete raw-to-final replay and fresh
external-department test remain local follow-up tasks. No paid calls made during
refactoring; OCR accuracy itself is not established by code regression.

The Correia and Luck OCR-ensemble/accuracy methodology is deferred to a future
major version.
