"""Answer a question from retrieved ATT&CK excerpts only, citing technique IDs inline.

Pipeline:
    1. hybrid retrieval -> top TOP_K techniques
    2. for each technique the prompt gets its description, plus its best-matching chunk
       when that is a different one (e.g. the detection text), so the model never sees
       a technique only through a side note
    3. each excerpt is labelled "[T1558.003] Kerberoasting (description)". The repeated
       chunk header (which also names the parent technique's ID) is dropped, so the only
       IDs in the prompt are the labels: a citation is valid iff it is one of them
    4. the model must cite IDs like [T1003.001] after each claim, and must answer
       "NOT COVERED: <reason>" when the excerpts don't answer the question

Citations are parsed from the whole answer text (bracketed or not).

Usage:
    python -m attack_rag.answer "how do attackers steal credentials from memory?"
"""

import argparse
import re
from dataclasses import asdict, dataclass
from typing import Any

from attack_rag.config import TECHNIQUES_PATH
from attack_rag.jsonl import read_jsonl
from attack_rag.providers import Provider, cached_complete, make_provider
from attack_rag.retrieve import Retriever, make_retrievers

TOP_K = 5
REFUSAL_PREFIX = "NOT COVERED"
_CITATION = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
_REFUSAL = re.compile(rf"^\W*{REFUSAL_PREFIX}\b", re.IGNORECASE)

# Prompt versions, all tried on dev only (see README). v1 refused too often (it wanted the
# question's exact words in an excerpt); v2 spelled out when to answer and refused even
# more; v3 says the excerpts usually contain the answer and keeps the refusal rule short.
# All are kept so results stay reproducible.
PROMPTS = {
    "v1": f"""You answer questions about attacker behavior using ONLY the MITRE ATT&CK \
excerpts given to you.

Rules:
1. Use only facts stated in the excerpts. Do not add outside knowledge.
2. After each sentence that uses an excerpt, cite its technique ID in square brackets, \
e.g. [T1003.001]. Cite only IDs that appear in the excerpt labels, and only the excerpt \
the fact comes from.
3. If the excerpts do not answer the question, reply with one line: \
"{REFUSAL_PREFIX}: " followed by a short reason. Do not guess.
4. Be concise: at most 150 words.""",
    "v2": f"""You answer questions about attacker behavior using ONLY the MITRE ATT&CK \
excerpts given to you.

Rules:
1. Use only facts stated in the excerpts. Do not add outside knowledge.
2. After each sentence that uses an excerpt, cite its technique ID in square brackets, \
e.g. [T1003.001]. Cite only IDs that appear in the excerpt labels, and only the excerpt \
the fact comes from.
3. Questions use everyday words; excerpts use ATT&CK terms. If an excerpt describes the \
behavior the question asks about, even in different words or more generally, answer from \
it. If only part of the question is covered, answer that part.
4. Only if NO excerpt is about what the question asks, reply with one line: \
"{REFUSAL_PREFIX}: " followed by a short reason. Never guess beyond the excerpts.
5. Be concise: at most 150 words.""",
    "v3": f"""Answer the question about attacker behavior using the MITRE ATT&CK excerpts \
below. The excerpts were selected because they are likely to be relevant, and they usually \
contain the answer, often in more technical words than the question.

- Explain what the excerpts say about the question, in at most 150 words.
- Use only facts from the excerpts, no outside knowledge.
- Cite the technique ID of the excerpt you used after each sentence, e.g. [T1003.001].

Only if none of the excerpts relates to the question at all, reply instead with one line: \
"{REFUSAL_PREFIX}: " and a short reason.""",
}
PROMPT_VERSION = "v1"  # chosen on dev, see results/prompt_tuning_dev.json
SYSTEM_PROMPT = PROMPTS[PROMPT_VERSION]


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str]  # IDs cited in the text, in order of first appearance
    context_ids: list[str]  # techniques whose excerpts were in the prompt, in rank order
    context_chunk_ids: list[str]  # the exact excerpts shown, in prompt order
    refused: bool
    served_by: str
    cached: bool

    @property
    def invalid_citations(self) -> list[str]:
        """Cited IDs that were not among the retrieved sources (made up or remembered)."""
        return [c for c in self.citations if c not in self.context_ids]


def extract_citations(text: str) -> list[str]:
    """Unique technique IDs mentioned in the text, in order of first appearance."""
    return list(dict.fromkeys(_CITATION.findall(text)))


def is_refusal(text: str) -> bool:
    """True when the answer opens with NOT COVERED, in any wrapping: **, [], quotes..."""
    return bool(_REFUSAL.match(text.strip()))


def chunk_body(chunk: dict[str, Any]) -> str:
    """Chunk text without its first line (the header repeated on every chunk)."""
    return chunk["text"].split("\n", 1)[1]


def excerpt_ids(technique_id: str, best_chunk_id: str) -> list[str]:
    """The technique's description, plus its best-matching chunk if that is another one."""
    description = f"{technique_id}:description:0"
    return [description] if best_chunk_id == description else [description, best_chunk_id]


def build_context(excerpts: list[tuple[str, str, str, str]]) -> str:
    """Blocks of '[ID] Name (kind)' + text, from (technique_id, name, kind, text) tuples."""
    return "\n\n".join(f"[{tid}] {name} ({kind})\n{text}" for tid, name, kind, text in excerpts)


def user_prompt(question: str, context: str) -> str:
    """The per-question message: labelled excerpts, then the question."""
    return f"Excerpts:\n\n{context}\n\nQuestion: {question}"


class Answerer:
    """Retrieval + generation, sharing one retriever and one provider."""

    def __init__(
        self,
        retriever: Retriever,
        provider: Provider,
        chunks: dict[str, dict[str, Any]],
        names: dict[str, str],
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.retriever = retriever
        self.provider = provider
        self.system_prompt = system_prompt
        self.chunks = chunks  # chunk_id -> chunk record
        self.names = names  # technique_id -> name

    def excerpts_for(self, question: str, k: int) -> list[str]:
        """Chunk IDs to show the model, grouped by technique in rank order."""
        chunk_ids: list[str] = []
        for hit in self.retriever.search(question, k):
            for cid in excerpt_ids(hit["technique_id"], hit["chunk_id"]):
                if cid in self.chunks:  # every technique has a description, but be safe
                    chunk_ids.append(cid)
        return chunk_ids

    def ask(self, question: str, k: int = TOP_K) -> Answer:
        """Retrieve, prompt, and parse one answer."""
        chunk_ids = self.excerpts_for(question, k)
        excerpts = [
            (c["technique_id"], self.names[c["technique_id"]], c["kind"], chunk_body(c))
            for c in (self.chunks[cid] for cid in chunk_ids)
        ]
        prompt = user_prompt(question, build_context(excerpts))
        completion, cached = cached_complete(self.provider, self.system_prompt, prompt)
        text = completion.text.strip()
        blocked = completion.served_by.endswith("(refused)")  # provider safety refusal
        return Answer(
            question=question,
            text=text,
            citations=extract_citations(text),
            context_ids=list(dict.fromkeys(tid for tid, *_ in excerpts)),
            context_chunk_ids=chunk_ids,
            refused=blocked or is_refusal(text),
            served_by=completion.served_by,
            cached=cached,
        )

    def excerpt_texts(self, chunk_ids: list[str]) -> list[str]:
        """The excerpts exactly as labelled in the prompt (for judges and human checks)."""
        return [
            build_context(
                [(c["technique_id"], self.names[c["technique_id"]], c["kind"], chunk_body(c))]
            )
            for c in (self.chunks[cid] for cid in chunk_ids)
        ]


def make_answerer(
    provider_name: str | None = None,
    model: str | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> Answerer:
    """The default pipeline: hybrid retrieval + Ollama (or Claude if a key is set)."""
    retrievers = make_retrievers()
    names = {t["id"]: t["name"] for t in read_jsonl(TECHNIQUES_PATH)}
    chunks = retrievers["dense"].by_id
    provider = make_provider(provider_name, model)
    return Answerer(retrievers["hybrid"], provider, chunks, names, PROMPTS[prompt_version])


def main() -> None:
    """Answer one question from the command line."""
    parser = argparse.ArgumentParser(description="Ask a question about ATT&CK techniques.")
    parser.add_argument("question")
    parser.add_argument("--provider", choices=("ollama", "anthropic"))
    parser.add_argument("--model")
    args = parser.parse_args()
    answer = make_answerer(args.provider, args.model).ask(args.question)
    print(answer.text)
    print("\n---")
    print({k: v for k, v in asdict(answer).items() if k not in ("question", "text")})


if __name__ == "__main__":
    main()
