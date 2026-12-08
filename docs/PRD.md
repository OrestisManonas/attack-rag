# attack-rag: Product Requirements Document

*Author: Orestis Manonas · December 2026 · Status: v1 built, v2 planned*

## Problem statement

Security analysts need fast answers about attack techniques that they can verify.
Today they choose between **slow but reliable** (searching the ATT&CK website by hand)
and **fast but untrustworthy** (a general AI chatbot). attack-rag aims to be both fast
and verifiable.

## 1. Users

- **Primary: SOC (Security Operations Center) analyst during an investigation.** Sees suspicious activity (an alert,
  a log, a report) and needs to quickly identify which attack technique it is, or
  double-check their own guess before acting.
- **Secondary: junior security analyst who is learning.** Needs to learn attack
  patterns and get reliable answers to their questions, so they get up to speed faster
  and depend less on senior colleagues.

When the needs of the two users conflict, the analyst under time pressure comes first.

## 2. Problem

- **Too much to remember.** MITRE ATT&CK has 706 techniques. Nobody remembers them all,
  so getting stuck on "which technique is this?" is normal.
- **Looking it up is slow.** Manual search takes time an analyst under pressure doesn't have.
- **General AI chatbots can't be trusted here.** They answer confidently even when wrong
  and can invent technique IDs that don't exist. (In testing, the local model cited technique IDs that
  don't exist; the citation check caught them.)
- **Mistakes are costly.** Acting on a wrong answer can mean misjudging or missing an
  attack, which leaves gaps in an organization's security.

## 3. Goals

1. **Faster answers.** Identify the right technique in seconds instead of a manual search.
2. **Less to remember.** The assistant does the remembering; juniors learn patterns by using it.
3. **Answers analysts can trust.** Every answer shows its sources, so checking takes one
   click. When it doesn't know, it says so instead of guessing.
4. **Earn more responsibility over time.** As the team sees it is reliable, they use it
   for more tasks without having to double-check everything.

## 4. Success metrics

Measured on the 30 held-out test questions (27 in scope) from a hand-checked 50-question set; the other 20 were used for tuning. With this few questions the numbers are rough: one question moves a rate by about 4 points. Full method in the [README](../README.md).

| Goal | Metric | Today |
|---|---|---|
| Faster answers / less to remember | Right technique in the top 5 search results (hybrid search; 26 of 27) | **96%** (95% CI 89–100%) |
| Trust | Cited IDs were actually in the retrieved sources (citation validity; the 4 misses all came from one answer) | **91%** |
| Trust | Answer cites the correct technique (citation correctness) | **74%** |
| Trust | Answers fully supported by their sources (LLM judge; agreed with a manual check on 10/10 answers) | **87%** |
| Earn responsibility | Says "I don't know" when it could have answered (5 of 27; lower is better) | **18.5%** |
| Faster answers | Time to answer vs. manual search | *not measured yet, planned user test* |

**Weakest metric:** citation correctness at 74%: about 1 in 4 in-scope questions doesn't get the correct technique cited, often because the small local model refused when it could have answered.

## 5. Requirements

| # | The product must... | Status |
|---|---|---|
| R1 | Answer questions about attack techniques in plain language | Built |
| R2 | Cite the source technique IDs in every answer, so the user can check in one click | Built |
| R3 | Flag any cited ID that wasn't in the retrieved sources, so invented IDs are visible | Built (citation check in CLI/API) |
| R3b | Never show an answer with invented IDs (remove them or regenerate the answer) | **Planned** |
| R4 | Say clearly when it isn't sure, instead of guessing | Built (needs tuning, see roadmap phase 2) |
| R5 | When it isn't sure, still show the closest matching techniques as hints, so the user can check them | **Planned** |
| R6 | Run locally, so sensitive security questions never leave the company | Built (default, via Ollama; the optional Claude provider sends questions to an external API) |

## 6. Non-goals

- **No automatic actions.** attack-rag only answers questions. It never blocks traffic,
  changes systems or acts on its own.
- **Only MITRE ATT&CK.** A narrow scope keeps answers precise and checkable. Covering all
  of cybersecurity would lower accuracy.
- **It does not replace the analyst.** In security even the best systems are sometimes
  wrong and mistakes are costly. A human always makes the final call (human-in-the-loop).

## 7. Roadmap

| Phase | What | Why this order |
|---|---|---|
| 1 | **Raise answer correctness** (citation correctness currently 74%) | Trust is the foundation: a fast tool that is wrong 1 in 4 times will not be used. |
| 2 | **R5: hints when unsure**, and reduce unnecessary "I don't know" answers (18.5%) | Once answers are accurate, make the uncertain cases useful instead of a dead end. |
| 3 | **User test: time saved** vs. manual search, with real analysts or security students | Prove the speed goal with real users, not just test questions. |
| 4 | **Go to market**: if the results are positive, define the target customers (e.g. small security teams) and how to reach them | Only scale once the product is proven to solve the problem. |
