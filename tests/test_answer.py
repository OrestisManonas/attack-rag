"""Tests for answer parsing and the answer pipeline (with fake retriever and LLM)."""

import pytest

from attack_rag.answer import Answerer, build_context, extract_citations, is_refusal
from attack_rag.providers import Completion
from attack_rag.retrieve import Hit


def test_extract_citations_unique_in_order():
    text = "Dump LSASS [T1003.001]. Also see T1003 and again [T1003.001]; not T12 or T12345."
    assert extract_citations(text) == ["T1003.001", "T1003"]


@pytest.mark.parametrize(
    ("text", "refused"),
    [
        ("NOT COVERED: no excerpt is about Python.", True),
        ("[NOT COVERED] The excerpts don't say.", True),
        ('**"Not covered:** nothing here', True),
        ("Attackers dump LSASS memory [T1003.001].", False),
        ("This is not covered by antivirus vendors [T1685].", False),
    ],
)
def test_is_refusal(text, refused):
    assert is_refusal(text) is refused


def test_build_context_labels_each_excerpt():
    assert build_context([("T1", "One", "description", "a"), ("T2", "Two", "detection", "b")]) == (
        "[T1] One (description)\na\n\n[T2] Two (detection)\nb"
    )


class FakeRetriever:
    name = "fake"

    def search(self, query: str, k: int) -> list[Hit]:
        return [
            Hit(technique_id="T1486", score=2.0, chunk_id="T1486:detection:0"),
            Hit(technique_id="T1490", score=1.0, chunk_id="T1490:description:0"),
        ][:k]


CHUNKS = {
    "T1486:description:0": {
        "technique_id": "T1486",
        "kind": "description",
        "text": "T1486 header (sub-technique of T1000)\nEncrypts files.",
    },
    "T1486:detection:0": {
        "technique_id": "T1486",
        "kind": "detection",
        "text": "T1486 header\nDetection: watch for mass renames.",
    },
    "T1490:description:0": {
        "technique_id": "T1490",
        "kind": "description",
        "text": "T1490 header\nDeletes shadow copies.",
    },
}
NAMES = {"T1486": "Data Encrypted for Impact", "T1490": "Inhibit System Recovery"}


class FakeProvider:
    name, model, config = "fake", "fake-model", {}

    def __init__(
        self,
        reply: str = "Files get encrypted [T1486]. Also [T9999].",
        served_by: str = "fake-model",
    ) -> None:
        self.reply, self.served_by = reply, served_by
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> Completion:
        self.prompts.append(user)
        return Completion(self.reply, self.served_by)


def test_context_has_description_plus_best_chunk_and_no_header_ids(tmp_path, monkeypatch):
    monkeypatch.setattr("attack_rag.providers.CACHE_DIR", tmp_path)
    provider = FakeProvider()
    answer = Answerer(FakeRetriever(), provider, CHUNKS, NAMES).ask("ransomware?")
    prompt = provider.prompts[0]
    assert "[T1486] Data Encrypted for Impact (description)\nEncrypts files." in prompt
    assert "[T1486] Data Encrypted for Impact (detection)\nDetection: watch" in prompt
    assert "T1000" not in prompt  # the parent ID from the chunk header is not shown
    assert answer.context_chunk_ids == [
        "T1486:description:0",
        "T1486:detection:0",
        "T1490:description:0",
    ]
    assert answer.context_ids == ["T1486", "T1490"]
    assert answer.citations == ["T1486", "T9999"] and not answer.refused and not answer.cached


def test_answers_are_cached(tmp_path, monkeypatch):
    monkeypatch.setattr("attack_rag.providers.CACHE_DIR", tmp_path)
    answerer = Answerer(FakeRetriever(), FakeProvider(), CHUNKS, NAMES)
    answerer.ask("q")
    assert answerer.ask("q").cached


def test_provider_safety_refusal_counts_as_refused_and_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr("attack_rag.providers.CACHE_DIR", tmp_path)
    provider = FakeProvider(reply="", served_by="claude-x (refused)")
    answerer = Answerer(FakeRetriever(), provider, CHUNKS, NAMES)
    assert answerer.ask("q").refused
    assert not answerer.ask("q").cached


def test_refusal_after_some_text_is_not_a_refusal():
    # Partial answers are scored as answers; the judge decides if they are grounded.
    assert not is_refusal("Attackers do X [T1]. NOT COVERED: the rest.")


def test_citation_at_sentence_end():
    assert extract_citations("Dump LSASS [T1003.001].") == ["T1003.001"]
