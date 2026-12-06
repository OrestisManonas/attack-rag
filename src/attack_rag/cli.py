"""Command line: ask one question, or chat in a loop.

attack-rag "how do attackers steal credentials from memory?"
attack-rag            # interactive: type questions, empty line to quit
"""

import argparse
import logging

import requests

from attack_rag.answer import Answer, Answerer, make_answerer
from attack_rag.config import TECHNIQUES_PATH
from attack_rag.jsonl import read_jsonl


def render(answer: Answer, urls: dict[str, str]) -> str:
    """The answer, then its sources with links; cited sources are marked with *."""
    lines = [answer.text, "", "Sources (* = cited):"]
    for tid in answer.context_ids:
        mark = "*" if tid in answer.citations else " "
        lines.append(f" {mark} {tid}  {urls.get(tid, '')}")
    if answer.invalid_citations:
        lines.append(
            f"Warning: cited IDs not in the sources: {', '.join(answer.invalid_citations)}"
        )
    return "\n".join(lines)


def loop(answerer: Answerer, urls: dict[str, str]) -> None:
    """Read questions until an empty line, Ctrl-D or Ctrl-C."""
    try:
        while question := input("\nQuestion (empty to quit): ").strip():
            print(render(answerer.ask(question), urls))
    except (EOFError, KeyboardInterrupt):
        print()


def main() -> None:
    """Entry point for the `attack-rag` command."""
    parser = argparse.ArgumentParser(description="Ask questions about MITRE ATT&CK.")
    parser.add_argument("question", nargs="?", help="omit for interactive mode")
    parser.add_argument("--provider", choices=("ollama", "anthropic"))
    parser.add_argument("--model")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    try:
        answerer = make_answerer(args.provider, args.model)
    except requests.RequestException:
        raise SystemExit("Can't reach Ollama. Start it (ollama serve) and try again.") from None
    urls = {t["id"]: t["url"] for t in read_jsonl(TECHNIQUES_PATH)}
    if args.question:
        print(render(answerer.ask(args.question), urls))
    else:
        loop(answerer, urls)


if __name__ == "__main__":
    main()
