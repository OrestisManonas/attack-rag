"""Tests for the LLM answer cache key."""

from attack_rag.providers import cache_key


class P:
    def __init__(self, config: dict) -> None:
        self.name, self.model, self.config = "ollama", "m", config


def test_cache_key_changes_with_any_setting_but_not_with_dict_order():
    base = cache_key(P({"a": 1, "b": 2}), "sys", "user")
    assert base == cache_key(P({"b": 2, "a": 1}), "sys", "user")
    assert base != cache_key(P({"a": 1, "b": 3}), "sys", "user")
    assert base != cache_key(P({"a": 1, "b": 2}), "sys", "other user")
