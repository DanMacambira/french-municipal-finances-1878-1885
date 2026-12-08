PYTHON ?= .venv/bin/python
SF ?= code/situation_financiere.py
SF_ARGS ?=

.PHONY: plan pilot ocr build test

plan:
	$(PYTHON) $(SF) plan $(SF_ARGS)

pilot:
	$(PYTHON) $(SF) ocr --max-pages 3 $(SF_ARGS)

ocr:
	$(PYTHON) $(SF) ocr $(SF_ARGS)

build:
	$(PYTHON) $(SF) build $(SF_ARGS)

test:
	$(PYTHON) -m pytest -q tests/

# Frozen v3 workflow. Legacy targets above remain available for diagnosis.
PIPELINE ?= code/ocr_pipeline.py
PIPELINE_CONFIG ?= config/ocr_pipeline.json
RUN ?= v3-replay
PIPELINE_ARGS ?=

.PHONY: pipeline-plan pipeline-replay pipeline-fresh pipeline-segment pipeline-test
pipeline-plan:
	$(PYTHON) $(PIPELINE) --config $(PIPELINE_CONFIG) primary
pipeline-replay:
	$(PYTHON) $(PIPELINE) --config $(PIPELINE_CONFIG) rebuild --name $(RUN) --mode replay $(PIPELINE_ARGS)
pipeline-fresh:
	$(PYTHON) $(PIPELINE) --config $(PIPELINE_CONFIG) rebuild --name $(RUN) --mode fresh $(PIPELINE_ARGS)
pipeline-segment:
	$(PYTHON) $(PIPELINE) --config $(PIPELINE_CONFIG) segment
pipeline-test: test
