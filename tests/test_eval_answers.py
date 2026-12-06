"""Tests for answer metrics, the judge parser, the human check and prompt selection."""

import csv

import pytest

from attack_rag.eval_answers import (
    agreement,
    answer_metrics,
    citation_report,
    export_check,
    judge,
    pick_for_human_check,
    select_prompt,
)
from attack_rag.providers import Completion

KNOWN = {"T1003", "T1003.001", "T1486", "T1059.001"}


def row(qid, gold, citations, context, refused=False, supported=True):
    r = {
        "qid": qid,
        "gold": gold,
        "citations": citations,
        "context_ids": context,
        "refused": refused,
        "question": f"question {qid}",
        "text": f"answer {qid}",
        "excerpts": ["[T1] One (description)\ntext"],
    }
    if not refused:
        r["judge"] = {"supported": supported, "unsupported_claim": "", "valid": True}
    return r


def test_citation_report_flags_ids_outside_context_and_counts_refusals():
    rows = [
        row("q1", ["T1486"], ["T1486", "T9999.001", "T1059.001"], ["T1486"]),
        row("q2", ["T1003"], ["T1003"], ["T1003"], refused=True),
    ]
    report = citation_report(rows, KNOWN)
    assert report["citations"] == 4 and report["citation_validity"] == 0.5
    assert report["citations_in_refusals"] == 1
    assert report["invalid_citations"] == [
        {"qid": "q1", "id": "T9999.001", "exists_in_attack": False},
        {"qid": "q1", "id": "T1059.001", "exists_in_attack": True},
    ]
    assert citation_report([row("q3", [], [], [])], KNOWN)["citation_validity"] is None


def test_answer_metrics_definitions():
    rows = [
        row("q1", ["T1003.001"], ["T1003.001"], ["T1003.001"]),  # correct
        row("q2", ["T1003.001"], ["T1003"], ["T1003"], supported=False),  # parent only
        row("q3", ["T1486"], [], ["T1486"], refused=True),  # false refusal
        row("q4", [], [], [], refused=True),  # good refusal
        row("q5", [], ["T1486"], ["T1486"]),  # answered out-of-scope
    ]
    m = answer_metrics(rows, KNOWN)
    assert m["citation_correctness"] == pytest.approx(1 / 3)
    assert m["citation_correctness_lenient"] == pytest.approx(2 / 3)
    assert m["false_refusal_rate"] == pytest.approx(1 / 3)
    assert m["oos_refusal_rate"] == 0.5
    assert m["groundedness"] == pytest.approx(2 / 3) and m["n_judged"] == 3
    assert m["groundedness_in_scope"] == 0.5


def test_judge_parses_json_and_flags_garbage():
    class Fake:
        name, model, config = "fake", "m", {}

        def __init__(self, text):
            self.text = text

        def complete(self, system, user):
            return Completion(self.text, "m")

    ok = judge(Fake('{"unsupported_claim": "", "supported": true}'), ["e"], "a")
    assert ok == {"supported": True, "unsupported_claim": "", "valid": True}
    bad = judge(Fake("I think yes"), ["e2"], "a2")
    assert bad["valid"] is False and bad["supported"] is False


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("attack_rag.providers.CACHE_DIR", tmp_path / "cache")


def test_human_check_sample_is_seeded_and_skips_refusals():
    rows = [row(f"q{i:02d}", ["T1486"], [], [], refused=(i % 3 == 0)) for i in range(30)]
    picked = pick_for_human_check(rows, n=10)
    assert len(picked) == 10 and not any(r["refused"] for r in picked)
    assert [r["qid"] for r in picked] == [r["qid"] for r in pick_for_human_check(rows, n=10)]
    assert len(pick_for_human_check(rows[:4], n=10)) == 2  # fewer candidates than n


def test_export_then_agreement_round_trip(tmp_path):
    rows = [row(f"q{i:02d}", ["T1486"], [], [], supported=(i % 2 == 0)) for i in range(12)]
    sheet = tmp_path / "check.csv"
    export_check(rows, sheet)
    with sheet.open(encoding="utf-8") as f:
        lines = list(csv.DictReader(f))
    for line in lines:  # the human says "yes" to everything
        line["HUMAN: supported?"] = "Yes"
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:  # with a BOM, like Excel
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    result = agreement(rows, sheet)
    judge_yes = sum(r["judge"]["supported"] for r in rows if r["qid"] in {x["qid"] for x in lines})
    assert result["n"] == 10 and result["agree"] == judge_yes
    assert result["confusion"]["human_yes_judge_no"] == 10 - judge_yes


def test_agreement_rejects_bad_labels(tmp_path):
    rows = [row("q01", ["T1486"], [], [])]
    sheet = tmp_path / "check.csv"
    sheet.write_text("qid,HUMAN: supported?\nq01,maybe\n")
    with pytest.raises(ValueError, match="yes/no"):
        agreement(rows, sheet)
    sheet.write_text("qid,HUMAN: supported?\nq99,yes\n")
    with pytest.raises(ValueError, match="not a judged answer"):
        agreement(rows, sheet)


def test_select_prompt_requires_all_oos_refused_then_best_correctness():
    table = {
        "v1": {"oos_refusal_rate": 1.0, "citation_correctness": 0.6},
        "v2": {"oos_refusal_rate": 0.5, "citation_correctness": 0.9},
        "v3": {"oos_refusal_rate": 1.0, "citation_correctness": 0.4},
    }
    assert select_prompt(table) == "v1"
