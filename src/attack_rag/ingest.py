"""Download the pinned MITRE ATT&CK release and turn it into searchable chunks.

Steps:
    1. Download enterprise-attack-<version>.json (STIX 2.1) and check its sha256.
    2. Parse live techniques and sub-techniques (skip revoked and deprecated ones).
    3. Attach detection text. Since ATT&CK v18 it is no longer a field on the technique:
       each technique is linked to a "detection strategy" whose "analytics" hold the
       platform-specific advice, so we follow those links.
    4. Chunk: every technique gets description chunks and detection chunks. Long texts
       are split between sentences into pieces of at most CHUNK_MAX_TOKENS tokens (counted
       with the embedding model's tokenizer), and every piece starts with the same header
       (ID, name, parent, tactics, platforms), so each chunk makes sense on its own.
       Ingest fails if any chunk would be longer than the model can read (512 tokens).

Descriptions keep their line breaks; only markup is removed.

Outputs (data/): techniques.jsonl, chunks.jsonl, manifest.json

Usage:
    python -m attack_rag.ingest
"""

import hashlib
import json
import logging
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

import requests
from transformers import AutoTokenizer

from attack_rag.config import (
    ATTACK_SHA256,
    ATTACK_URL,
    ATTACK_VERSION,
    CHUNK_MAX_TOKENS,
    CHUNKS_PATH,
    EMBED_MAX_TOKENS,
    EMBED_MODEL,
    EMBED_REVISION,
    MANIFEST_PATH,
    RAW_PATH,
    TECHNIQUES_PATH,
)
from attack_rag.jsonl import write_jsonl

log = logging.getLogger(__name__)
StixObject = dict[str, Any]


class Technique(TypedDict):
    id: str  # e.g. "T1003.001"
    name: str
    parent_id: str | None  # "T1003" for a sub-technique, else None
    parent_name: str | None
    tactics: list[str]
    platforms: list[str]
    description: str
    detection: str
    url: str


class Chunk(TypedDict):
    chunk_id: str  # e.g. "T1003.001:description:0"
    technique_id: str
    kind: str  # "description" or "detection"
    text: str


# --- download -------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file, read in blocks."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url: str, path: Path, expected_sha256: str) -> Path:
    """Download once, then verify the hash on every run."""
    if not path.exists():
        log.info("Downloading %s", url)
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"{path} has sha256 {actual}, expected {expected_sha256}")
    return path


# --- parsing --------------------------------------------------------------------------

_CITATION = re.compile(r"\s*\(Citation:[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
# Only formatting tags. Placeholders like <username> or <PID> are real content and stay.
_HTML_TAG = re.compile(r"</?(?:code|b|br)\s*/?>")
_MD_FORMAT = re.compile(r"`|\*\*")
_SPACES = re.compile(r"[ \t]+")


def clean_text(text: str) -> str:
    """Remove ATT&CK markup: citation markers, link URLs, formatting tags and marks."""
    text = _CITATION.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _HTML_TAG.sub("", text)
    text = _MD_FORMAT.sub("", text)
    return _SPACES.sub(" ", text).strip()


def attack_reference(obj: StixObject) -> tuple[str, str] | None:
    """The (external_id, url) pair from the object's mitre-attack reference."""
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and "external_id" in ref:
            return ref["external_id"], ref.get("url", "")
    return None


def is_live(obj: StixObject) -> bool:
    """False for revoked or deprecated objects (kept in STIX only for history)."""
    return not obj.get("revoked", False) and not obj.get("x_mitre_deprecated", False)


def detection_by_technique(objects: list[StixObject]) -> dict[str, str]:
    """Map technique STIX id -> detection text (strategy name + its analytics)."""
    by_id = {o["id"]: o for o in objects}
    texts: dict[str, list[str]] = defaultdict(list)
    for rel in objects:
        if rel["type"] != "relationship" or rel["relationship_type"] != "detects":
            continue
        strategy = by_id.get(rel["source_ref"])
        if not strategy or not is_live(strategy):
            continue
        parts = [strategy["name"] + "."]
        for ref in strategy.get("x_mitre_analytic_refs", []):
            analytic = by_id.get(ref)
            if analytic and is_live(analytic) and analytic.get("description"):
                platforms = ", ".join(analytic.get("x_mitre_platforms", []))
                parts.append(f"[{platforms}] {clean_text(analytic['description'])}")
        texts[rel["target_ref"]].append(" ".join(parts))
    # v20.1 links exactly one strategy per technique; if several, keep them apart.
    return {tech: "\n".join(parts) for tech, parts in texts.items()}


def parse_techniques(objects: list[StixObject]) -> list[Technique]:
    """All live (sub-)techniques, sorted by ID."""
    detections = detection_by_technique(objects)
    patterns = [o for o in objects if o["type"] == "attack-pattern" and is_live(o)]
    names = {ref[0]: o["name"] for o in patterns if (ref := attack_reference(o))}
    techniques: list[Technique] = []
    for obj in patterns:
        ref = attack_reference(obj)
        if ref is None:
            continue
        tech_id, url = ref
        parent_id = tech_id.split(".")[0] if "." in tech_id else None
        techniques.append(
            Technique(
                id=tech_id,
                name=obj["name"],
                parent_id=parent_id,
                parent_name=names.get(parent_id) if parent_id else None,
                tactics=[
                    p["phase_name"]
                    for p in obj.get("kill_chain_phases", [])
                    if p.get("kill_chain_name") == "mitre-attack"
                ],
                platforms=obj.get("x_mitre_platforms", []),
                description=clean_text(obj.get("description", "")),
                detection=detections.get(obj["id"], ""),
                url=url,
            )
        )
    return sorted(techniques, key=lambda t: t["id"])


# --- chunking -------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


LengthFn = Callable[[str], int]


def word_count(text: str) -> int:
    return len(text.split())


def split_text(text: str, max_len: int, length: LengthFn = word_count) -> list[str]:
    """Split text into pieces of at most max_len (measured by `length`).

    Cuts between sentences. A single sentence longer than max_len is cut between words.
    """
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text.strip()):
        for part in _hard_split(sentence, max_len, length):
            candidate = f"{current} {part}".strip()
            if current and length(candidate) > max_len:
                pieces.append(current)
                candidate = part
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _hard_split(sentence: str, max_len: int, length: LengthFn) -> list[str]:
    """Cut one over-long sentence between words; short sentences pass through unchanged."""
    if length(sentence) <= max_len:
        return [sentence]
    parts: list[str] = []
    current: list[str] = []
    for word in sentence.split():
        if current and length(" ".join([*current, word])) > max_len:
            parts.append(" ".join(current))
            current = []
        current.append(word)
    parts.append(" ".join(current))
    return parts


def header(tech: Technique) -> str:
    """Context repeated at the top of every chunk of a technique."""
    title = f"{tech['id']} {tech['name']}"
    if tech["parent_id"]:
        title += f" (sub-technique of {tech['parent_id']} {tech['parent_name']})"
    return (
        f"{title}. Tactics: {', '.join(tech['tactics'])}. "
        f"Platforms: {', '.join(tech['platforms'])}."
    )


def make_chunks(
    tech: Technique, max_len: int = CHUNK_MAX_TOKENS, length: LengthFn = word_count
) -> list[Chunk]:
    """Description and detection chunks for one technique, each starting with its header."""
    chunks: list[Chunk] = []
    for kind, body in (("description", tech["description"]), ("detection", tech["detection"])):
        if not body:
            continue
        label = "" if kind == "description" else "Detection: "
        for i, piece in enumerate(split_text(body, max_len, length)):
            chunks.append(
                Chunk(
                    chunk_id=f"{tech['id']}:{kind}:{i}",
                    technique_id=tech["id"],
                    kind=kind,
                    text=f"{header(tech)}\n{label}{piece}",
                )
            )
    return chunks


def token_counter() -> LengthFn:
    """Counts tokens exactly as the embedding model will (without special tokens)."""
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL, revision=EMBED_REVISION)
    return lambda text: len(tokenizer.tokenize(text))


def check_chunk_lengths(chunks: list[Chunk], length: LengthFn) -> int:
    """Fail loudly if a chunk is longer than the model reads. Returns the longest length."""
    lengths = {c["chunk_id"]: length(c["text"]) + 2 for c in chunks}  # + [CLS] and [SEP]
    too_long = {cid: n for cid, n in lengths.items() if n > EMBED_MAX_TOKENS}
    if too_long:
        raise ValueError(f"Chunks over {EMBED_MAX_TOKENS} tokens: {too_long}")
    return max(lengths.values())


def main() -> None:
    """Download, parse, chunk and write data/ (see module docstring)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raw = download(ATTACK_URL, RAW_PATH, ATTACK_SHA256)
    objects = json.loads(raw.read_text())["objects"]
    techniques = parse_techniques(objects)
    length = token_counter()
    chunks = [c for t in techniques for c in make_chunks(t, CHUNK_MAX_TOKENS, length)]
    max_tokens = check_chunk_lengths(chunks, length)
    write_jsonl(TECHNIQUES_PATH, techniques)
    write_jsonl(CHUNKS_PATH, chunks)
    manifest = {
        "attack_version": ATTACK_VERSION,
        "source_url": ATTACK_URL,
        "source_sha256": ATTACK_SHA256,
        "techniques": len(techniques),
        "subtechniques": sum(t["parent_id"] is not None for t in techniques),
        "without_detection": sum(not t["detection"] for t in techniques),
        "chunks": len(chunks),
        "chunks_by_kind": {
            kind: sum(c["kind"] == kind for c in chunks) for kind in ("description", "detection")
        },
        "chunk_max_tokens": CHUNK_MAX_TOKENS,
        "longest_chunk_tokens": max_tokens,
        "embed_model": EMBED_MODEL,
        "embed_revision": EMBED_REVISION,
        "techniques_sha256": sha256_file(TECHNIQUES_PATH),
        "chunks_sha256": sha256_file(CHUNKS_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    log.info("%s", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
