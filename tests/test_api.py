"""Tests for the HTTP API and the CLI rendering, with a fake pipeline (no models needed)."""

import pytest
import requests
from fastapi.testclient import TestClient

from attack_rag.answer import Answer
from attack_rag.api import app, get_answerer, get_techniques
from attack_rag.cli import render

TECHNIQUES = {
    "T1486": {
        "name": "Data Encrypted for Impact",
        "url": "https://attack.mitre.org/techniques/T1486",
    },
    "T1490": {
        "name": "Inhibit System Recovery",
        "url": "https://attack.mitre.org/techniques/T1490",
    },
}


def fake_answer(question: str) -> Answer:
    return Answer(
        question=question,
        text="Files are encrypted for ransom [T1486]. See also [T1562.001].",
        citations=["T1486", "T1562.001"],
        context_ids=["T1486", "T1490"],
        context_chunk_ids=["T1486:description:0", "T1490:description:0"],
        refused=False,
        served_by="fake-model",
        cached=False,
    )


class FakeAnswerer:
    def ask(self, question: str, k: int = 5) -> Answer:
        return fake_answer(question)


class DownAnswerer:
    def ask(self, question: str, k: int = 5) -> Answer:
        raise requests.ConnectionError("ollama is down")


@pytest.fixture
def client():
    # No `with TestClient(...)`: the lifespan (which loads the real models) is skipped.
    app.dependency_overrides[get_answerer] = FakeAnswerer
    app.dependency_overrides[get_techniques] = lambda: TECHNIQUES
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_ask_returns_answer_sources_and_flags_invalid_citations(client):
    response = client.post("/ask", json={"question": "what is ransomware?"})
    assert response.status_code == 200
    body = response.json()
    assert body["citations"] == ["T1486", "T1562.001"]
    assert body["invalid_citations"] == ["T1562.001"]
    assert [(s["id"], s["cited"]) for s in body["sources"]] == [("T1486", True), ("T1490", False)]
    assert body["sources"][0]["url"].endswith("/T1486")


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "valid?", "k": 50}).status_code == 422


def test_ask_returns_503_when_the_llm_is_down(client):
    app.dependency_overrides[get_answerer] = DownAnswerer
    response = client.post("/ask", json={"question": "what is ransomware?"})
    assert response.status_code == 503 and "ConnectionError" in response.json()["detail"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_cli_render_marks_cited_sources_and_warns():
    out = render(fake_answer("q"), {t: v["url"] for t, v in TECHNIQUES.items()})
    assert " * T1486  https://attack.mitre.org/techniques/T1486" in out
    assert "   T1490" in out
    assert "Warning: cited IDs not in the sources: T1562.001" in out
