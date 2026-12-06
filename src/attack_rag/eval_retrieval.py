"""Evaluate BM25 vs dense vs hybrid retrieval on the labeled questions.

For each method and each in-scope question, rank the top RANK_DEPTH techniques and score
them with attack_rag.metrics (Recall@1/5/10 and MRR, strict and lenient). With only 20-30
questions, every average also gets a bootstrap 95% confidence interval.

Writes results/retrieval_<split>.json with the settings, data versions and per-question
rankings, so every number in the README can be traced back.

Usage:
    python -m attack_rag.eval_retrieval --split dev
"""

import argparse
import json
import logging
import random
import subprocess
from datetime import date
from typing import Any

from attack_rag import retrieve
from attack_rag.config import (
    ATTACK_VERSION,
    EMBED_MODEL,
    EMBED_REVISION,
    EVAL_DIR,
    MANIFEST_PATH,
    RESULTS_DIR,
    SEED,
)
from attack_rag.jsonl import read_jsonl
from attack_rag.metrics import METRIC_NAMES, average, score_question

log = logging.getLogger(__name__)

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RANK_DEPTH = 10  # deepest k we report
BOOTSTRAP_SAMPLES = 1000
CI_METRICS = ("strict_recall@5", "strict_mrr")
TABLE_METRICS = (
    "strict_recall@1",
    "strict_recall@5",
    "strict_recall@10",
    "strict_mrr",
    "lenient_recall@5",
    "lenient_mrr",
)


def load_questions(split: str) -> list[dict[str, Any]]:
    """In-scope questions of one split (out-of-scope ones have no gold IDs to rank)."""
    return [q for q in read_jsonl(QUESTIONS_PATH) if q["split"] == split and q["gold"]]


def bootstrap_ci(values: list[float], seed: int = SEED) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean.

    Every method and metric uses the same seed (common random numbers), so differences
    between them don't come from different resamples.
    """
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choices(values, k=len(values))) / len(values) for _ in range(BOOTSTRAP_SAMPLES)
    )
    return means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def paired_bootstrap(a: list[float], b: list[float], seed: int = SEED) -> dict[str, float]:
    """Mean of a - b over the same questions, its 95% CI, and how often the resampled
    difference is <= 0 (a one-sided p-value for "a is not better than b")."""
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(BOOTSTRAP_SAMPLES):
        idx = rng.choices(range(n), k=n)
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return {
        "diff": sum(x - y for x, y in zip(a, b, strict=True)) / n,
        "ci_low": diffs[int(0.025 * BOOTSTRAP_SAMPLES)],
        "ci_high": diffs[int(0.975 * BOOTSTRAP_SAMPLES) - 1],
        "p_not_better": sum(d <= 0 for d in diffs) / BOOTSTRAP_SAMPLES,
    }


def compare_to_hybrid(results: dict[str, dict[str, Any]], metric: str) -> dict[str, Any]:
    """Paired bootstrap of hybrid minus each other method on one metric."""
    hybrid = [q[metric] for q in results["hybrid"]["per_question"]]
    return {
        f"hybrid - {name}": paired_bootstrap(hybrid, [q[metric] for q in res["per_question"]])
        for name, res in results.items()
        if name != "hybrid"
    }


def evaluate(retriever: retrieve.Retriever, questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank every question with one method and score it."""
    per_question = []
    for q in questions:
        ranked = [h["technique_id"] for h in retriever.search(q["question"], RANK_DEPTH)]
        per_question.append(
            {"qid": q["qid"], "type": q["type"], "gold": q["gold"], "ranked": ranked}
            | score_question(ranked, q["gold"])
        )
    scores = [{m: r[m] for m in METRIC_NAMES} for r in per_question]
    summary = average(scores)
    cis = {m: bootstrap_ci([s[m] for s in scores]) for m in CI_METRICS}
    return {"summary": summary, "ci95": cis, "per_question": per_question}


def git_commit() -> str:
    """Current commit, with '-dirty' if there are uncommitted changes to tracked files."""
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
    )
    commit = head.stdout.strip() or "unknown"
    return f"{commit}-dirty" if status.stdout.strip() else commit


def format_table(results: dict[str, dict[str, Any]]) -> str:
    """Markdown table: one row per method."""
    header = "| method | " + " | ".join(TABLE_METRICS) + " |"
    lines = [header, "|" + "---|" * (len(TABLE_METRICS) + 1)]
    for name, res in results.items():
        cells = [f"{res['summary'][m]:.3f}" for m in TABLE_METRICS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    """Run all retrieval methods on one split and save results/retrieval_<split>.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    questions = load_questions(args.split)
    retrievers = retrieve.make_retrievers()
    results = {name: evaluate(r, questions) for name, r in retrievers.items()}
    record = {
        "date": date.today().isoformat(),
        "split": args.split,
        "n_questions": len(questions),
        "git_commit": git_commit(),
        "settings": {
            "attack_version": ATTACK_VERSION,
            "chunks_sha256": json.loads(MANIFEST_PATH.read_text())["chunks_sha256"],
            "embed_model": EMBED_MODEL,
            "embed_revision": EMBED_REVISION,
            "query_prefix": retrieve.QUERY_PREFIX,
            "rrf_k": retrieve.RRF_K,
            "hybrid_depth": retrieve.HYBRID_DEPTH,
            "rank_depth": RANK_DEPTH,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "seed": SEED,
        },
        "methods": results,
        "paired": {m: compare_to_hybrid(results, m) for m in CI_METRICS},
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"retrieval_{args.split}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    log.info(
        "%s split, %d in-scope questions\n%s", args.split, len(questions), format_table(results)
    )
    for name, res in results.items():
        log.info(
            "%-6s CI95 %s",
            name,
            {m: f"[{lo:.2f}, {hi:.2f}]" for m, (lo, hi) in res["ci95"].items()},
        )
    for metric, comparisons in record["paired"].items():
        for name, c in comparisons.items():
            log.info(
                "%s %-16s %+.3f [%+.2f, %+.2f] p%s",
                metric,
                name,
                c["diff"],
                c["ci_low"],
                c["ci_high"],
                "<0.001" if c["p_not_better"] == 0 else f"={c['p_not_better']:.3f}",
            )
    log.info("Wrote %s", path)


if __name__ == "__main__":
    main()
