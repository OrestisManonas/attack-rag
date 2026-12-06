"""Retrieval metrics: Recall@k and MRR, with strict and lenient matching.

Matching rules (documented in the README):
    strict   a retrieved ID counts only if it equals a gold ID exactly.
    lenient  also counts a direct parent/child: T1003 for gold T1003.001, or T1003.001
             for gold T1003. Siblings (T1003.002 for gold T1003.001) never count.

Recall@k for a question = share of its gold IDs found in the top k (so a question with two
gold IDs and one found scores 0.5). MRR = 1 / rank of the first relevant result (0 if none).
Out-of-scope questions have no gold IDs and are left out of these metrics.
"""

from collections.abc import Sequence
from statistics import mean

KS = (1, 5, 10)


def parent(technique_id: str) -> str:
    """'T1003.001' -> 'T1003'; a top-level ID is its own parent."""
    return technique_id.split(".")[0]


def matches(retrieved: str, gold: str, lenient: bool) -> bool:
    """Does one retrieved ID count as finding one gold ID?"""
    if retrieved == gold:
        return True
    if not lenient:
        return False
    # Direct parent/child only: one ID is the top-level parent of the other. Two different
    # IDs can't both be each other's parent, and siblings satisfy neither side.
    return retrieved == parent(gold) or gold == parent(retrieved)


def recall_at_k(ranked: Sequence[str], gold: Sequence[str], k: int, lenient: bool) -> float:
    """Share of gold IDs matched by something in the top k."""
    top = ranked[:k]
    found = sum(any(matches(r, g, lenient) for r in top) for g in gold)
    return found / len(gold)


def reciprocal_rank(ranked: Sequence[str], gold: Sequence[str], lenient: bool) -> float:
    """1 / position of the first retrieved ID that matches any gold ID (0 if none)."""
    for rank, retrieved in enumerate(ranked, start=1):
        if any(matches(retrieved, g, lenient) for g in gold):
            return 1.0 / rank
    return 0.0


METRIC_NAMES = tuple(
    f"{mode}_{m}" for mode in ("strict", "lenient") for m in (*(f"recall@{k}" for k in KS), "mrr")
)


def score_question(ranked: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    """All metrics for one question, strict and lenient."""
    scores: dict[str, float] = {}
    for mode, lenient in (("strict", False), ("lenient", True)):
        for k in KS:
            scores[f"{mode}_recall@{k}"] = recall_at_k(ranked, gold, k, lenient)
        scores[f"{mode}_mrr"] = reciprocal_rank(ranked, gold, lenient)
    return scores


def average(per_question: Sequence[dict[str, float]]) -> dict[str, float]:
    """Mean of every metric over questions."""
    if not per_question:
        raise ValueError("No questions to average")
    return {name: mean(q[name] for q in per_question) for name in METRIC_NAMES}
