"""Build the search indexes over data/chunks.jsonl.

Two indexes, so retrieval methods can be compared:
    dense   Chroma collection of bge-small embeddings (cosine), saved in data/index/chroma
    BM25    keyword index. It builds in well under a second for ~1,600 chunks, so it is
            rebuilt in memory from chunks.jsonl when needed instead of being saved
            (no pickle files to version). This module defines how text is tokenized for it.

Usage:
    python -m attack_rag.index
"""

import json
import logging
import re
from functools import lru_cache
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from attack_rag.config import CHUNKS_PATH, EMBED_MODEL, EMBED_REVISION, INDEX_DIR, MANIFEST_PATH
from attack_rag.jsonl import read_jsonl

log = logging.getLogger(__name__)

COLLECTION = "attack_chunks"
CHROMA_DIR = INDEX_DIR / "chroma"
INDEX_MANIFEST_PATH = INDEX_DIR / "index_manifest.json"
EMBED_BATCH = 64

# A small English stopword list: enough to stop BM25 from rewarding "the", "may", "to".
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "this",
        "to",
        "used",
        "use",
        "uses",
        "using",
        "via",
        "was",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "do",
        "does",
        "did",
        "these",
        "those",
        "they",
        "them",
        "there",
        "then",
        "than",
        "also",
        "other",
    ]
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens for BM25. Keeps IDs and names like t1003.001 or lsass.exe whole."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def load_chunks() -> list[dict[str, Any]]:
    """All chunks written by ingest."""
    return read_jsonl(CHUNKS_PATH)


def build_bm25(chunks: list[dict[str, Any]]) -> BM25Okapi:
    """Keyword index over the chunk texts (same order as `chunks`)."""
    return BM25Okapi([tokenize(c["text"]) for c in chunks])


@lru_cache(maxsize=1)
def embedder() -> SentenceTransformer:
    """Loaded once per process (the model is ~130 MB)."""
    return SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION)


def chroma_collection() -> chromadb.Collection:
    """The saved dense index (built by `main`)."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(COLLECTION)


def build_dense(chunks: list[dict[str, Any]]) -> int:
    """(Re)create the Chroma collection. Returns the number of chunks indexed."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    vectors = embedder().encode(
        [c["text"] for c in chunks],
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=vectors.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[{"technique_id": c["technique_id"], "kind": c["kind"]} for c in chunks],
    )
    return collection.count()


def main() -> None:
    """Build the dense index and check the BM25 one; write data/index/index_manifest.json."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    chunks = load_chunks()
    n_dense = build_dense(chunks)
    bm25 = build_bm25(chunks)
    data_manifest = json.loads(MANIFEST_PATH.read_text())
    manifest = {
        "embed_model": EMBED_MODEL,
        "embed_revision": EMBED_REVISION,
        "dense_chunks": n_dense,
        "bm25_chunks": bm25.corpus_size,
        "attack_version": data_manifest["attack_version"],
        "chunks_sha256": data_manifest["chunks_sha256"],
    }
    INDEX_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    log.info("%s", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
