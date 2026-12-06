"""Tests for the bootstrap helpers that back the README's confidence intervals."""

from attack_rag.eval_retrieval import bootstrap_ci, paired_bootstrap


def test_ci_of_constant_values_is_that_constant():
    assert bootstrap_ci([0.5] * 10) == (0.5, 0.5)


def test_bootstrap_is_reproducible_with_the_same_seed():
    values = [0.0, 1.0, 0.5, 1.0, 0.0, 0.25]
    assert bootstrap_ci(values, seed=1) == bootstrap_ci(values, seed=1)


def test_ci_contains_the_mean():
    low, high = bootstrap_ci([0.0, 1.0] * 10)
    assert low <= 0.5 <= high


def test_paired_bootstrap_of_identical_methods_shows_no_difference():
    a = [0.0, 1.0, 0.5, 1.0]
    result = paired_bootstrap(a, a)
    assert result["diff"] == 0 and result["p_not_better"] == 1.0


def test_paired_bootstrap_detects_a_strictly_better_method():
    result = paired_bootstrap([1.0] * 20, [0.0] * 20)
    assert result["diff"] == 1.0 and result["ci_low"] == 1.0 and result["p_not_better"] == 0.0
