# Reproduce everything: `make all`. Each target is one pipeline stage.
PY := .venv/bin/python

.PHONY: help setup data index eval-retrieval eval test lint all

help:           ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:          ## create the virtualenv and install pinned dependencies
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt -e . --no-deps

data:           ## download pinned ATT&CK STIX, parse, chunk -> data/
	$(PY) -m attack_rag.ingest

index:          ## build the dense (Chroma) index; BM25 is built in memory when used
	$(PY) -m attack_rag.index

eval-retrieval: ## Recall@k / MRR of bm25, dense, hybrid on dev and test -> results/
	$(PY) -m attack_rag.eval_retrieval --split dev
	$(PY) -m attack_rag.eval_retrieval --split test

eval: eval-retrieval ## reproduce every number in the README (answer evals are added later)

test:           ## run unit tests
	.venv/bin/pytest -q

lint:           ## check style
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests

all: data index eval ## everything (more stages are added as they are built)
