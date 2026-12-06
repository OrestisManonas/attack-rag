# attack-rag API image: ingest + index on start, then serve /ask on port 8000.
# The LLM is NOT in the image: it runs in Ollama on the host (see docker-compose.yml).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf
# Runs as root for simplicity (local demo); nothing is exposed but port 8000.

WORKDIR /app

# 1. Dependencies (cached layer). torch first, from PyTorch's CPU-only index only: this
#    keeps the image several GB smaller (no CUDA). Then the full pinned requirements from
#    PyPI only, which sees torch==2.15.0 already satisfied.
COPY requirements.txt .
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# 2. The project itself.
COPY pyproject.toml Makefile ./
COPY src ./src
RUN pip install --no-deps -e .

# 3. Bake the pinned embedding model and tokenizer into the image (offline start).
RUN python -c "from attack_rag.index import embedder; from attack_rag.ingest import token_counter; \
embedder(); token_counter()"
# From here on, never reach Hugging Face: a model mismatch should fail, not download.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
ENTRYPOINT ["/entrypoint.sh"]
