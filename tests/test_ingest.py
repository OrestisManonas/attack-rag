"""Tests for STIX parsing and chunking, on a tiny hand-made bundle."""

from attack_rag.ingest import clean_text, make_chunks, parse_techniques, split_text


def pattern(stix_id: str, tech_id: str, name: str, **extra: object) -> dict:
    return {
        "type": "attack-pattern",
        "id": stix_id,
        "name": name,
        "description": f"{name} description.",
        "kill_chain_phases": [
            {"kill_chain_name": "mitre-attack", "phase_name": "credential-access"},
            {"kill_chain_name": "other-framework", "phase_name": "ignored"},
        ],
        "x_mitre_platforms": ["Windows"],
        "external_references": [
            {"source_name": "mitre-attack", "external_id": tech_id, "url": f"https://x/{tech_id}"}
        ],
        **extra,
    }


DEAD_STRATEGY = {
    "type": "x-mitre-detection-strategy",
    "id": "ds--dead",
    "name": "Old strategy",
    "x_mitre_deprecated": True,
    "x_mitre_analytic_refs": [],
}

BUNDLE = [
    DEAD_STRATEGY,
    {
        "type": "relationship",
        "id": "rel--0",
        "relationship_type": "detects",
        "source_ref": "ds--dead",
        "target_ref": "ap--1",
    },
    pattern("ap--1", "T1003", "OS Credential Dumping"),
    pattern("ap--2", "T1003.001", "LSASS Memory"),
    pattern("ap--3", "T9999", "Old Revoked", revoked=True),
    pattern("ap--4", "T9998", "Old Deprecated", x_mitre_deprecated=True),
    {
        "type": "x-mitre-detection-strategy",
        "id": "ds--1",
        "name": "Watch LSASS",
        "x_mitre_analytic_refs": ["an--1"],
    },
    {
        "type": "x-mitre-analytic",
        "id": "an--1",
        "description": "Monitor handles to lsass.exe.",
        "x_mitre_platforms": ["Windows"],
    },
    {
        "type": "relationship",
        "id": "rel--1",
        "relationship_type": "detects",
        "source_ref": "ds--1",
        "target_ref": "ap--2",
    },
]


def test_parse_skips_revoked_and_deprecated_and_links_parent():
    techs = {t["id"]: t for t in parse_techniques(BUNDLE)}
    assert set(techs) == {"T1003", "T1003.001"}
    sub = techs["T1003.001"]
    assert sub["parent_id"] == "T1003" and sub["parent_name"] == "OS Credential Dumping"
    assert sub["tactics"] == ["credential-access"] and sub["url"] == "https://x/T1003.001"
    assert techs["T1003"]["parent_id"] is None


def test_detection_comes_from_linked_strategy_and_analytics():
    techs = {t["id"]: t for t in parse_techniques(BUNDLE)}
    assert techs["T1003.001"]["detection"] == "Watch LSASS. [Windows] Monitor handles to lsass.exe."
    assert techs["T1003"]["detection"] == ""


def test_clean_text_removes_markup_but_keeps_words():
    raw = "Use [Mimikatz](https://a.org/S0002) <code>sekurlsa</code>. (Citation: X)"
    assert clean_text(raw) == "Use Mimikatz sekurlsa."


def test_split_text_cuts_between_sentences():
    text = "One two three. Four five six. Seven."
    assert split_text(text, 4) == ["One two three.", "Four five six. Seven."]
    assert split_text(text, 7) == ["One two three. Four five six. Seven."]


def test_split_text_hard_splits_an_overlong_sentence():
    pieces = split_text("a b c d e f g.", 3)
    assert pieces == ["a b c", "d e f", "g."]
    assert all(len(p.split()) <= 3 for p in pieces)


def test_clean_text_regression_real_style_markup():
    raw = (
        "Adversaries may run <b>`net user`</b>.<br> **Note:** see "
        "[LSASS Memory](https://attack.mitre.org/techniques/T1003/001) "
        "(Citation: Microsoft LSA 2021)(Citation: Ex) for <username>."
    )
    cleaned = clean_text(raw)
    assert "Citation" not in cleaned and "](" not in cleaned and "<b>" not in cleaned
    assert cleaned == "Adversaries may run net user. Note: see LSASS Memory for <username>."


def test_every_chunk_carries_id_and_header():
    tech = {t["id"]: t for t in parse_techniques(BUNDLE)}["T1003.001"]
    chunks = make_chunks(tech)
    assert [c["kind"] for c in chunks] == ["description", "detection"]
    for chunk in chunks:
        assert chunk["technique_id"] == "T1003.001"
        first_line = chunk["text"].splitlines()[0]
        assert first_line == (
            "T1003.001 LSASS Memory (sub-technique of T1003 OS Credential Dumping). "
            "Tactics: credential-access. Platforms: Windows."
        )
