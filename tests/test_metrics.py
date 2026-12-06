"""Tests for retrieval metrics, including the sub-technique matching rules."""

import pytest

from attack_rag.metrics import average, matches, recall_at_k, reciprocal_rank, score_question


@pytest.mark.parametrize(
    ("retrieved", "gold", "strict", "lenient"),
    [
        ("T1003.001", "T1003.001", True, True),  # exact
        ("T1003", "T1003.001", False, True),  # parent of gold
        ("T1003.001", "T1003", False, True),  # child of gold
        ("T1003.002", "T1003.001", False, False),  # sibling never counts
        ("T1055", "T1003", False, False),  # unrelated
        ("T1055.001", "T1003", False, False),  # child of a different parent
    ],
)
def test_matching_rules(retrieved, gold, strict, lenient):
    assert matches(retrieved, gold, lenient=False) is strict
    assert matches(retrieved, gold, lenient=True) is lenient


def test_recall_counts_share_of_gold_found():
    ranked = ["T1133", "T1021.001", "T1078"]
    assert recall_at_k(ranked, ["T1133", "T1078"], k=1, lenient=False) == 0.5
    assert recall_at_k(ranked, ["T1133", "T1078"], k=3, lenient=False) == 1.0


def test_reciprocal_rank_uses_first_relevant_position():
    assert reciprocal_rank(["A", "B", "T1486"], ["T1486"], lenient=False) == pytest.approx(1 / 3)
    assert reciprocal_rank(["A", "B"], ["T1486"], lenient=False) == 0.0
    assert reciprocal_rank(["T1003", "T1003.001"], ["T1003.001"], lenient=True) == 1.0


def test_score_and_average():
    q1 = score_question(["T1003.001"], ["T1003.001"])
    q2 = score_question(["X"], ["T1003.001"])
    avg = average([q1, q2])
    assert avg["strict_recall@1"] == 0.5 and avg["strict_mrr"] == 0.5


def test_average_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        average([])
