"""LLM providers behind one tiny interface: `complete(system, user) -> Completion`.

    OllamaProvider     local and free (default), qwen2.5:3b-instruct
    AnthropicProvider  Claude via the official SDK, used when ANTHROPIC_API_KEY is set

Every request setting that can change an answer is in `provider.config`, and that is part
of the cache key, so changing a setting never serves a stale cached answer.
"""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Protocol

import requests

from attack_rag.config import CACHE_DIR, SEED

DEFAULT_OLLAMA_MODEL = "qwen2.5:3b-instruct"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"


@dataclass(frozen=True)
class Completion:
    text: str
    served_by: str  # the model that actually answered (can differ after a fallback)


class Provider(Protocol):
    """Anything that turns a system + user message into text."""

    name: str
    model: str
    config: dict[str, Any]

    def complete(self, system: str, user: str) -> Completion: ...


class OllamaProvider:
    """Calls a local Ollama server's /api/chat endpoint (OLLAMA_HOST, default localhost)."""

    name = "ollama"

    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL, schema: dict | None = None) -> None:
        self.model = model
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        # temperature 0 + fixed seed: as repeatable as a local model gets. The digest
        # identifies the exact weights (a re-pulled tag can point to new ones).
        self.config: dict[str, Any] = {
            "options": {"temperature": 0, "seed": SEED},
            "digest": self.model_digest(),
        }
        if schema:
            self.config["format"] = schema  # constrained decoding to a JSON schema

    def model_digest(self) -> str:
        """The installed model's weights hash, from Ollama's /api/tags."""
        response = requests.get(f"{self.host}/api/tags", timeout=30)
        response.raise_for_status()
        for entry in response.json().get("models", []):
            if entry["name"] in (self.model, f"{self.model}:latest"):
                return entry["digest"]
        raise RuntimeError(f"Model {self.model!r} is not pulled in Ollama ({self.host})")

    def complete(self, system: str, user: str) -> Completion:
        request_config = {k: v for k, v in self.config.items() if k != "digest"}
        response = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                **request_config,
            },
            timeout=300,
        )
        response.raise_for_status()
        body = response.json()
        return Completion(body["message"]["content"], body.get("model", self.model))


class AnthropicProvider:
    """Calls Claude through the official `anthropic` SDK."""

    name = "anthropic"

    def __init__(self, model: str = DEFAULT_ANTHROPIC_MODEL, schema: dict | None = None) -> None:
        import anthropic  # imported lazily: only needed for this provider

        self.model = model
        self.client = anthropic.Anthropic()
        self.config: dict[str, Any] = {
            "max_tokens": 4000,
            "output_config": {"effort": "low"},  # short, grounded answers; keeps cost down
            # Security text can occasionally trip a safety classifier; server-side
            # fallbacks retry a declined request on another model in the same call.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if schema:
            self.config["output_config"]["format"] = {"type": "json_schema", "schema": schema}

    def complete(self, system: str, user: str) -> Completion:
        response = self.client.beta.messages.create(
            model=self.model,
            system=system,
            messages=[{"role": "user", "content": user}],
            **self.config,
        )
        if response.stop_reason == "refusal":
            return Completion("", f"{response.model} (refused)")
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(text, response.model)


def make_provider(
    name: str | None = None, model: str | None = None, schema: dict | None = None
) -> Provider:
    """Ollama by default; Anthropic if asked for (or if name is None and a key is set)."""
    if name is None:
        name = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "ollama"
    if name == "ollama":
        return OllamaProvider(model or DEFAULT_OLLAMA_MODEL, schema)
    if name == "anthropic":
        return AnthropicProvider(model or DEFAULT_ANTHROPIC_MODEL, schema)
    raise ValueError(f"Unknown provider {name!r}")


def cache_key(provider: Provider, system: str, user: str) -> str:
    """Hash of everything that can change the answer."""
    payload = json.dumps(
        [provider.name, provider.model, provider.config, system, user], sort_keys=True
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def cached_complete(provider: Provider, system: str, user: str) -> tuple[Completion, bool]:
    """(completion, was_cached). Re-running an evaluation reuses the saved answers."""
    path = CACHE_DIR / f"{cache_key(provider, system, user)}.json"
    if path.exists():
        data = json.loads(path.read_text())
        return Completion(data["text"], data["served_by"]), True
    completion = provider.complete(system, user)
    if completion.served_by.endswith("(refused)"):
        return completion, False  # don't cache safety refusals: a retry may succeed
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file, then rename: an interrupted run never leaves half a file.
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump({"text": completion.text, "served_by": completion.served_by}, f)
    os.replace(f.name, path)
    return completion, False
