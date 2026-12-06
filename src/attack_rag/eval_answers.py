"""Evaluate generated answers: citations, refusals and groundedness.

Metrics (per split):
    citation_validity      share of cited IDs that were really in the answer's context
                           (catches made-up IDs and IDs remembered from pretraining).
                           Counts every citation, also those inside refusals.
    citation_correctness   share of in-scope questions whose answer cites >= 1 gold ID
    oos_refusal_rate       share of out-of-scope questions correctly answered NOT COVERED
    false_refusal_rate     share of in-scope questions wrongly answered NOT COVERED
    groundedness           share of non-refused answers an LLM judge says are fully
                           supported by their excerpts. The judge sees the excerpts and the
                           answer, not the question. Also reported over in-scope answers only.

Refused in-scope answers count as failures for citation_correctness (and show up in
false_refusal_rate too).

The judge should not be the model that wrote the answers: by default it is Claude if
ANTHROPIC_API_KEY is set, otherwise llama3.1:8b in Ollama (a different model family).
How far to trust the judge is measured by comparing it with a human on 10 answers
(`export-check` writes the sheet, `agreement` scores it).

Usage:
    python -m attack_rag.eval_answers tune          # every prompt version on dev
    python -m attack_rag.eval_answers run --split dev
    python -m attack_rag.eval_answers export-check --split test
    python -m attack_rag.eval_answers agreement --split test --labels path/to/check.csv
"""

import argparse
import csv
import json
import logging
import os
import random
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from attack_rag.answer import PROMPT_VERSION, PROMPTS, TOP_K, Answerer, make_answerer
from attack_rag.config import ATTACK_VERSION, EVAL_DIR, RESULTS_DIR, SEED, TECHNIQUES_PATH
from attack_rag.eval_retrieval import git_commit
from attack_rag.jsonl import read_jsonl, write_jsonl
from attack_rag.metrics import matches
from attack_rag.providers import Provider, cached_complete, make_provider

log = logging.getLogger(__name__)

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
JUDGE_OLLAMA_MODEL = "llama3.1:8b"
HUMAN_CHECK_SIZE = 10

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "unsupported_claim": {"type": "string"},
        "supported": {"type": "boolean"},
    },
    "required": ["unsupported_claim", "supported"],
}
JUDGE_SYSTEM = """You check whether an answer is fully supported by the source excerpts.
Go through the answer claim by claim. A claim is supported only if the excerpts state it
(paraphrase is fine). Ignore citation brackets like [T1003] themselves; judge the content.
Respond with JSON: first "unsupported_claim" (quote the first claim that the excerpts do not
support, or "" if there is none), then "supported" (true only if every claim is supported)."""


# --- generation ------------------------------------------------------------------------


def answers_path(split: str, suffix: str = "") -> Path:
    """results/answers_<split><suffix>.jsonl (suffix like '_v2' for tuning runs)."""
    return RESULTS_DIR / f"answers_{split}{suffix}.jsonl"


def generate(answerer: Answerer, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Answer every question; keep the excerpts so judges and humans can check them."""
    rows = []
    for i, q in enumerate(questions, 1):
        answer = answerer.ask(q["question"])
        excerpts = answerer.excerpt_texts(answer.context_chunk_ids)
        rows.append(
            {"qid": q["qid"], "type": q["type"], "gold": q["gold"]}
            | asdict(answer)
            | {"excerpts": excerpts}
        )
        log.info(
            "%2d/%d %s refused=%s cites=%s",
            i,
            len(questions),
            q["qid"],
            answer.refused,
            answer.citations,
        )
    return rows


# --- judging ---------------------------------------------------------------------------


def make_judge() -> Provider:
    """Claude if a key is set, else a different local model family than the answerer."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return make_provider("anthropic", schema=JUDGE_SCHEMA)
    return make_provider("ollama", JUDGE_OLLAMA_MODEL, schema=JUDGE_SCHEMA)


def judge_prompt(excerpts: list[str], answer: str) -> str:
    sources = "\n\n".join(f"Excerpt {i}:\n{text}" for i, text in enumerate(excerpts, 1))
    return f"{sources}\n\nAnswer to check:\n{answer}"


def judge(provider: Provider, excerpts: list[str], answer: str) -> dict[str, Any]:
    """The judge's verdict; an unparseable reply counts as 'not supported' and is flagged."""
    completion, _ = cached_complete(provider, JUDGE_SYSTEM, judge_prompt(excerpts, answer))
    try:
        verdict = json.loads(completion.text)
        return {
            "supported": bool(verdict["supported"]),
            "unsupported_claim": str(verdict.get("unsupported_claim", "")),
            "valid": True,
        }
    except (json.JSONDecodeError, KeyError, TypeError):
        return {"supported": False, "unsupported_claim": completion.text[:200], "valid": False}


# --- metrics ---------------------------------------------------------------------------


def share(numerator: int, denominator: int) -> float | None:
    """numerator / denominator, or None when there is nothing to divide by."""
    return numerator / denominator if denominator else None


def citation_report(rows: list[dict[str, Any]], known_ids: set[str]) -> dict[str, Any]:
    """Citation validity, plus which invalid IDs were cited and why they are invalid."""
    cited = [(r["qid"], c, c in r["context_ids"]) for r in rows for c in r["citations"]]
    invalid = [
        {"qid": qid, "id": cid, "exists_in_attack": cid in known_ids}
        for qid, cid, ok in cited
        if not ok
    ]
    return {
        "citations": len(cited),
        "citation_validity": share(sum(ok for *_, ok in cited), len(cited)),
        "citations_in_refusals": sum(len(r["citations"]) for r in rows if r["refused"]),
        "invalid_citations": invalid,
    }


def answer_metrics(rows: list[dict[str, Any]], known_ids: set[str]) -> dict[str, Any]:
    """All answer metrics for one split (see module docstring)."""
    in_scope = [r for r in rows if r["gold"]]
    oos = [r for r in rows if not r["gold"]]
    answered = [r for r in rows if not r["refused"]]

    def cites_gold(r: dict[str, Any], lenient: bool) -> bool:
        return any(matches(c, g, lenient) for c in r["citations"] for g in r["gold"])

    judged = [r for r in answered if "judge" in r]
    judged_in_scope = [r for r in judged if r["gold"]]

    def grounded(group: list[dict[str, Any]]) -> float | None:
        return share(sum(r["judge"]["supported"] for r in group), len(group))

    return {
        "n_questions": len(rows),
        "n_in_scope": len(in_scope),
        "n_out_of_scope": len(oos),
        **citation_report(rows, known_ids),
        "citation_correctness": share(sum(cites_gold(r, False) for r in in_scope), len(in_scope)),
        "citation_correctness_lenient": share(
            sum(cites_gold(r, True) for r in in_scope), len(in_scope)
        ),
        "oos_refusal_rate": share(sum(r["refused"] for r in oos), len(oos)),
        "false_refusal_rate": share(sum(r["refused"] for r in in_scope), len(in_scope)),
        "groundedness": grounded(judged),
        "groundedness_in_scope": grounded(judged_in_scope),
        "n_judged": len(judged),
        "judge_invalid": sum(not r["judge"]["valid"] for r in judged),
    }


# --- human check -----------------------------------------------------------------------


def pick_for_human_check(rows: list[dict[str, Any]], n: int = HUMAN_CHECK_SIZE) -> list[dict]:
    """A seeded random sample of non-refused answers (refusals have nothing to ground)."""
    candidates = sorted((r for r in rows if not r["refused"]), key=lambda r: r["qid"])
    return sorted(
        random.Random(SEED).sample(candidates, min(n, len(candidates))), key=lambda r: r["qid"]
    )


def export_check(rows: list[dict[str, Any]], path: Path) -> None:
    """CSV for a human: question, excerpts, answer, and an empty verdict column."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["qid", "Question", "Answer", "Sources (excerpts)", "HUMAN: supported?"])
        for r in pick_for_human_check(rows):
            sources = "\n\n".join(r["excerpts"])
            writer.writerow([r["qid"], r["question"], r["text"], sources, ""])


_YES, _NO = {"yes", "y", "true"}, {"no", "n", "false"}


def agreement(rows: list[dict[str, Any]], labels_path: Path) -> dict[str, Any]:
    """How often the judge gave the same verdict as the human, plus the 2x2 table.

    With n=10 we report raw agreement and the counts; a kappa would be unstable.
    """
    by_qid = {r["qid"]: r for r in rows}
    expected = {r["qid"] for r in pick_for_human_check(rows)}
    pairs = []
    # utf-8-sig: also reads CSVs that Excel saved with a byte-order mark
    with labels_path.open(encoding="utf-8-sig") as f:
        for line in csv.DictReader(f):
            qid, human = line["qid"], line["HUMAN: supported?"].strip().lower()
            if qid not in by_qid or "judge" not in by_qid[qid]:
                raise ValueError(f"{qid}: not a judged answer in this split")
            if human not in _YES | _NO:
                raise ValueError(f"{qid}: expected yes/no, got {human!r}")
            pairs.append(
                {"qid": qid, "human": human in _YES, "judge": by_qid[qid]["judge"]["supported"]}
            )
    if {p["qid"] for p in pairs} != expected:
        raise ValueError(f"Labelled qids differ from the sampled ones: {sorted(expected)}")
    agree = sum(p["human"] == p["judge"] for p in pairs)
    confusion = {
        f"human_{h}_judge_{j}": sum(
            p["human"] == (h == "yes") and p["judge"] == (j == "yes") for p in pairs
        )
        for h in ("yes", "no")
        for j in ("yes", "no")
    }
    return {
        "n": len(pairs),
        "agree": agree,
        "agreement": share(agree, len(pairs)),
        "confusion": confusion,
        "pairs": pairs,
    }


# --- CLI -------------------------------------------------------------------------------


def evaluate(split: str, prompt_version: str, suffix: str = "") -> dict[str, Any]:
    """Generate, judge and score one split; save answers and metrics; return the record."""
    questions = [q for q in read_jsonl(QUESTIONS_PATH) if q["split"] == split]
    answerer = make_answerer(prompt_version=prompt_version)
    rows = generate(answerer, questions)
    judge_provider = make_judge()
    for r in rows:
        if not r["refused"]:
            r["judge"] = judge(judge_provider, r["excerpts"], r["text"])
    write_jsonl(answers_path(split, suffix), rows)
    known_ids = {t["id"] for t in read_jsonl(TECHNIQUES_PATH)}
    record = {
        "date": date.today().isoformat(),
        "split": split,
        "git_commit": git_commit(),
        "settings": {
            "attack_version": ATTACK_VERSION,
            "retriever": answerer.retriever.name,
            "top_k": TOP_K,
            "answer_provider": answerer.provider.name,
            "answer_model": answerer.provider.model,
            "answer_config": answerer.provider.config,
            "prompt_version": prompt_version,
            "system_prompt": answerer.system_prompt,
            "judge_provider": judge_provider.name,
            "judge_model": judge_provider.model,
            "judge_config": judge_provider.config,
            "judge_system_prompt": JUDGE_SYSTEM,
        },
        "metrics": answer_metrics(rows, known_ids),
    }
    path = RESULTS_DIR / f"answers_{split}{suffix}_metrics.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    shown = {k: v for k, v in record["metrics"].items() if k != "invalid_citations"}
    log.info(
        "%s %s\n%s\ninvalid citations: %s",
        split,
        prompt_version,
        json.dumps(shown, indent=2),
        record["metrics"]["invalid_citations"],
    )
    return record


TUNING_KEYS = (
    "citation_validity",
    "citation_correctness",
    "citation_correctness_lenient",
    "oos_refusal_rate",
    "false_refusal_rate",
    "groundedness",
)


def select_prompt(table: dict[str, dict[str, Any]]) -> str:
    """The selection rule, fixed before comparing: highest citation_correctness among
    versions that refuse every out-of-scope dev question (ties: lowest version name)."""
    eligible = [v for v, m in table.items() if m["oos_refusal_rate"] == 1.0]
    return max(sorted(eligible), key=lambda v: table[v]["citation_correctness"])


def tune() -> None:
    """Run every prompt version on dev and write results/prompt_tuning_dev.json."""
    table: dict[str, dict[str, Any]] = {}
    for version in PROMPTS:
        record = evaluate("dev", version, suffix=f"_{version}")
        table[version] = {k: record["metrics"][k] for k in TUNING_KEYS} | {
            "git_commit": record["git_commit"],
            "answers": answers_path("dev", f"_{version}").name,
        }
    selected = select_prompt(table)
    out = {
        "date": date.today().isoformat(),
        "rule": " ".join((select_prompt.__doc__ or "").split()),
        "selected": selected,
        "in_use": PROMPT_VERSION,
        "versions": table,
    }
    (RESULTS_DIR / "prompt_tuning_dev.json").write_text(json.dumps(out, indent=2) + "\n")
    log.info("selected %s (in use: %s)", selected, PROMPT_VERSION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tune")
    for name in ("run", "export-check", "agreement"):
        p = sub.add_parser(name)
        p.add_argument("--split", choices=("dev", "test"), required=True)
        if name == "export-check":
            p.add_argument("--out", type=Path, required=True)
        if name == "agreement":
            p.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.command == "tune":
        tune()
        return
    if args.command == "run":
        evaluate(args.split, PROMPT_VERSION)
        return
    rows = read_jsonl(answers_path(args.split))
    if args.command == "export-check":
        export_check(rows, args.out)
        log.info("Wrote %s", args.out)
    else:
        result = agreement(rows, args.labels)
        path = RESULTS_DIR / f"judge_agreement_{args.split}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        log.info("judge agreed with the human on %d/%d", result["agree"], result["n"])


if __name__ == "__main__":
    main()
