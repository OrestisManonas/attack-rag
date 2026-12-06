"""Tests for the retrieval interface: grouping, fusion and the BM25 retriever."""

from attack_rag.config import EMBED_MODEL, EMBED_REVISION
from attack_rag.index import index_is_current, tokenize
from attack_rag.retrieve import (
    BM25Retriever,
    Hit,
    HybridRetriever,
    best_per_technique,
    reciprocal_rank_fusion,
)

CHUNKS = [
    {
        "chunk_id": "T1003.001:description:0",
        "technique_id": "T1003.001",
        "text": "LSASS memory dumping steals credentials with Mimikatz",
    },
    {
        "chunk_id": "T1003.001:detection:0",
        "technique_id": "T1003.001",
        "text": "Detection: monitor process access to lsass.exe",
    },
    {
        "chunk_id": "T1486:description:0",
        "technique_id": "T1486",
        "text": "Ransomware encrypts files on disk for impact",
    },
    {
        "chunk_id": "T1566:description:0",
        "technique_id": "T1566",
        "text": "Phishing emails with malicious attachments",
    },
]


def hit(tid: str, score: float = 0.0) -> Hit:
    return Hit(technique_id=tid, score=score, chunk_id=f"{tid}:description:0")


def test_tokenize_keeps_ids_and_filenames_whole_and_drops_stopwords():
    assert tokenize("How do attackers use T1003.001 on lsass.exe?") == [
        "attackers",
        "t1003.001",
        "lsass.exe",
    ]


def test_best_per_technique_keeps_best_chunk_once_per_technique():
    scored = [(CHUNKS[0], 0.2), (CHUNKS[1], 0.9), (CHUNKS[2], 0.5)]
    hits = best_per_technique(scored)
    assert [h["technique_id"] for h in hits] == ["T1003.001", "T1486"]
    assert hits[0]["chunk_id"] == "T1003.001:detection:0" and hits[0]["score"] == 0.9


def test_best_per_technique_breaks_ties_by_id():
    scored = [(CHUNKS[3], 1.0), (CHUNKS[2], 1.0)]
    assert [h["technique_id"] for h in best_per_technique(scored)] == ["T1486", "T1566"]


def test_rrf_rewards_agreement_between_rankings():
    bm25 = [hit("A"), hit("B"), hit("C")]
    dense = [hit("B"), hit("C"), hit("A")]
    fused = reciprocal_rank_fusion([bm25, dense], rrf_k=60)
    assert [h["technique_id"] for h in fused] == ["B", "A", "C"]
    assert abs(fused[0]["score"] - (1 / 62 + 1 / 61)) < 1e-12


def test_rrf_includes_items_found_by_only_one_method():
    fused = reciprocal_rank_fusion([[hit("A")], [hit("Z")]])
    assert {h["technique_id"] for h in fused} == {"A", "Z"}


def test_bm25_retriever_returns_top_k_techniques():
    retriever = BM25Retriever(CHUNKS)
    hits = retriever.search("ransomware encrypting files", k=2)
    assert hits[0]["technique_id"] == "T1486"
    assert len(hits) <= 2 and len({h["technique_id"] for h in hits}) == len(hits)
    assert retriever.search("lsass.exe", k=1)[0]["technique_id"] == "T1003.001"


def test_bm25_never_returns_techniques_without_any_matching_word():
    hits = BM25Retriever(CHUNKS).search("ransomware", k=10)
    assert [h["technique_id"] for h in hits] == ["T1486"]
    assert BM25Retriever(CHUNKS).search("zzzz nothing matches", k=10) == []


class StubRetriever:
    def __init__(self, name: str, ranking: list[str]) -> None:
        self.name, self.ranking = name, ranking

    def search(self, query: str, k: int) -> list[Hit]:
        return [hit(t) for t in self.ranking[:k]]


def test_hybrid_fuses_its_parts_and_respects_k():
    a = StubRetriever("a", ["X", "Y", "Z"])
    b = StubRetriever("b", ["Y", "W"])
    hits = HybridRetriever([a, b]).search("q", k=2)
    assert [h["technique_id"] for h in hits] == ["Y", "X"]


def test_index_is_rebuilt_only_when_chunks_or_model_change():
    data = {"chunks_sha256": "abc"}
    built = {"chunks_sha256": "abc", "embed_model": EMBED_MODEL, "embed_revision": EMBED_REVISION}
    assert index_is_current(data, built)
    assert not index_is_current({"chunks_sha256": "new"}, built)
    assert not index_is_current(data, built | {"embed_revision": "other"})
    assert not index_is_current(data, {})
