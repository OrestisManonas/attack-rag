"""HTTP API: POST /ask with a question, get a grounded answer with its sources.

    uvicorn attack_rag.api:app --port 8000
    curl -s localhost:8000/ask -H 'content-type: application/json' \
         -d '{"question": "how do attackers steal credentials from memory?"}'

The pipeline (embedding model, indexes, LLM provider) is loaded once at startup, so the
server refuses to start if Ollama is not reachable (fail fast). If the LLM goes away later,
/ask answers 503. Requests run in FastAPI's thread pool and share one pipeline: fine for a
demo, not tuned for heavy concurrent load.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import requests
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from attack_rag.answer import TOP_K, Answerer, make_answerer
from attack_rag.config import ATTACK_VERSION, TECHNIQUES_PATH
from attack_rag.jsonl import read_jsonl


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=TOP_K, ge=1, le=10, description="techniques to retrieve")


class Source(BaseModel):
    id: str
    name: str
    url: str
    cited: bool  # did the answer cite it?


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[str]
    invalid_citations: list[str]  # cited IDs that were not in the retrieved sources
    sources: list[Source]
    model: str
    attack_version: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the pipeline once, not per request."""
    app.state.answerer = make_answerer()
    app.state.techniques = {t["id"]: t for t in read_jsonl(TECHNIQUES_PATH)}
    yield


app = FastAPI(title="attack-rag", version="0.1.0", lifespan=lifespan)


def get_answerer(request: Request) -> Answerer:
    """The pipeline loaded at startup (replaced by a fake in tests)."""
    return request.app.state.answerer


def get_techniques(request: Request) -> dict[str, dict[str, Any]]:
    """Technique ID -> record (name, URL, ...)."""
    return request.app.state.techniques


def is_provider_error(error: Exception) -> bool:
    """Network/API errors from Ollama (requests) or Claude (anthropic SDK)."""
    if isinstance(error, requests.RequestException):
        return True
    try:
        import anthropic
    except ImportError:
        return False
    return isinstance(error, anthropic.APIError)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check for Docker."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    answerer: Annotated[Answerer, Depends(get_answerer)],
    techniques: Annotated[dict[str, dict[str, Any]], Depends(get_techniques)],
) -> AskResponse:
    """Answer one question from ATT&CK, with the sources it was allowed to use."""
    try:
        answer = answerer.ask(body.question, body.k)
    except Exception as error:
        if not is_provider_error(error):
            raise
        raise HTTPException(503, f"LLM provider unavailable ({type(error).__name__})") from error
    return AskResponse(
        answer=answer.text,
        refused=answer.refused,
        citations=answer.citations,
        invalid_citations=answer.invalid_citations,
        sources=[
            Source(
                id=tid,
                name=techniques[tid]["name"],
                url=techniques[tid]["url"],
                cited=tid in answer.citations,
            )
            for tid in answer.context_ids
        ],
        model=answer.served_by,
        attack_version=ATTACK_VERSION,
    )
