"""Three retrieval methods behind one interface: BM25, dense and hybrid.

All of them search *chunks* but return *techniques*: a technique's score is the score of
its best-matching chunk, so a technique with many chunks is not counted several times.

    bm25    keyword overlap (rank-bm25 over our tokenizer)
    dense   cosine similarity of bge-small embeddings (Chroma). We ask Chroma for *all*
            ~1,500 chunks, so every technique gets a rank; Chroma's approximate (HNSW)
            search was checked to give the same top-10 as exact brute force at this size.
    hybrid  Reciprocal Rank Fusion of the two rankings: score = sum of 1 / (RRF_K + rank).
            It uses only ranks, so the very different BM25 and cosine scales never mix.

Usage:
    python -m attack_rag.retrieve "how do attackers steal credentials from memory?"
"""

import argparse
from collections.abc import Iterable
from typing import Any, Protocol, TypedDict

from attack_rag.index import build_bm25, chroma_collection, embedder, load_chunks, tokenize

# bge v1.5 was trained with this instruction in front of short search queries.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60  # the standard constant from the original RRF paper (Cormack et al., 2009)
HYBRID_DEPTH = 100  # how deep each method's ranking goes into the fusion


class Hit(TypedDict):
    technique_id: str
    score: float
    chunk_id: str  # the technique's best-matching chunk


class Retriever(Protocol):
    """Anything with a name and a search method can be evaluated the same way."""

    name: str

    def search(self, query: str, k: int) -> list[Hit]:
        """Up to k *unique techniques*, best first. Fewer if fewer match at all."""
        ...


def best_per_technique(scored_chunks: Iterable[tuple[dict[str, Any], float]]) -> list[Hit]:
    """Keep each technique's best chunk; sort by score, then ID (deterministic ties)."""
    best: dict[str, Hit] = {}
    for chunk, score in scored_chunks:
        tid = chunk["technique_id"]
        if tid not in best or score > best[tid]["score"]:
            best[tid] = Hit(technique_id=tid, score=float(score), chunk_id=chunk["chunk_id"])
    return sorted(best.values(), key=lambda h: (-h["score"], h["technique_id"]))


class BM25Retriever:
    """Keyword search. Chunks with no matching word (score 0) are never returned."""

    name = "bm25"

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.bm25 = build_bm25(chunks)

    def search(self, query: str, k: int) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        matched = ((c, s) for c, s in zip(self.chunks, scores, strict=True) if s > 0)
        return best_per_technique(matched)[:k]


class DenseRetriever:
    """Semantic search with bge-small embeddings stored in Chroma."""

    name = "dense"

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.collection = chroma_collection()

    def search(self, query: str, k: int) -> list[Hit]:
        vector = embedder().encode([QUERY_PREFIX + query], normalize_embeddings=True)
        result = self.collection.query(
            query_embeddings=vector.tolist(),
            n_results=self.collection.count(),  # all chunks: a full ranking
        )
        # Chroma returns cosine *distance*; similarity = 1 - distance.
        pairs = (
            (self.by_id[cid], 1.0 - dist)
            for cid, dist in zip(result["ids"][0], result["distances"][0], strict=True)
        )
        return best_per_technique(pairs)[:k]


def reciprocal_rank_fusion(rankings: list[list[Hit]], rrf_k: int = RRF_K) -> list[Hit]:
    """Fuse technique rankings. The chunk shown is the one from the best-ranked list."""
    fused: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            tid = hit["technique_id"]
            if tid not in fused:
                fused[tid] = Hit(technique_id=tid, score=0.0, chunk_id=hit["chunk_id"])
            fused[tid]["score"] += 1.0 / (rrf_k + rank)
    return sorted(fused.values(), key=lambda h: (-h["score"], h["technique_id"]))


class HybridRetriever:
    """Reciprocal Rank Fusion of any retrievers (here BM25 and dense)."""

    name = "hybrid"

    def __init__(self, parts: list[Retriever], depth: int = HYBRID_DEPTH) -> None:
        self.parts = parts
        self.depth = depth

    def search(self, query: str, k: int) -> list[Hit]:
        rankings = [part.search(query, self.depth) for part in self.parts]
        return reciprocal_rank_fusion(rankings)[:k]


def make_retrievers() -> dict[str, Retriever]:
    """All three methods, sharing one copy of the chunks and indexes."""
    chunks = load_chunks()
    bm25, dense = BM25Retriever(chunks), DenseRetriever(chunks)
    return {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever([bm25, dense])}


def main() -> None:
    """Print each method's top-k techniques for one question."""
    parser = argparse.ArgumentParser(description="Show top techniques for a question.")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    for name, retriever in make_retrievers().items():
        hits = retriever.search(args.query, args.k)
        print(f"{name:7s}", "  ".join(f"{h['technique_id']} ({h['score']:.3f})" for h in hits))


if __name__ == "__main__":
    main()
