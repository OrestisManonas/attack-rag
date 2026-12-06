#!/bin/sh
# Container start: build the data and index, then serve the API. Each step is the same
# command `make` runs locally. On restarts both are quick: the STIX download is kept in a
# volume, and the index is only rebuilt when the chunks or the model changed.
set -e

echo "[1/3] ingest: download pinned ATT&CK, parse, chunk"
python -m attack_rag.ingest

echo "[2/3] index: embed chunks into Chroma (skipped if up to date)"
python -m attack_rag.index

echo "[3/3] api: http://localhost:8000 (Ollama at ${OLLAMA_HOST})"
exec uvicorn attack_rag.api:app --host 0.0.0.0 --port 8000
