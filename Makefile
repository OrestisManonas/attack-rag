# Reproduce everything: `make all`. Each target is one pipeline stage.
PY := .venv/bin/python

.PHONY: help setup api docker data index eval-retrieval tune eval-answers eval test lint all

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

tune:           ## try every answer prompt version on dev -> results/prompt_tuning_dev.json
	$(PY) -m attack_rag.eval_answers tune

eval-answers: tune ## answer + judge dev and test with the selected prompt (needs Ollama)
	$(PY) -m attack_rag.eval_answers run --split dev
	$(PY) -m attack_rag.eval_answers run --split test
	$(PY) -m attack_rag.eval_answers agreement --split test --labels eval/human_check_test.csv

eval: eval-retrieval eval-answers ## reproduce every number in the README

api:            ## run the HTTP API on http://localhost:8000 (docs at /docs)
	.venv/bin/uvicorn attack_rag.api:app --port 8000

docker:         ## ingest + index + API in Docker (Ollama must run on the host)
	docker compose up --build

test:           ## run unit tests
	.venv/bin/pytest -q

lint:           ## check style
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests

all: data index eval ## everything: data, index, every evaluation
