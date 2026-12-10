# attack-rag

A question-answering assistant over the **MITRE ATT&CK** knowledge base. Ask
*"how do attackers steal credentials from memory?"* and get an answer built only from
ATT&CK, with the technique IDs it used (e.g. `[T1003.001]`) and links to each source.

The assistant is the small part. The main point of the project is **measuring** it: a
50-question test set with human-checked labels, three retrieval methods compared with
confidence intervals, and answer metrics that catch made-up citations, wrong refusals and
unsupported claims. Everything runs locally and for free (sentence-transformers, Chroma,
Ollama), with Claude as an option.

**Headline results (test set, frozen settings, run once):**
- **Hybrid retrieval** puts the right technique first for **80%** of questions and in the
  top 5 for **96%** (MRR 0.883). That is better than keyword search (BM25, MRR 0.714;
  difference +0.17, 95% CI [+0.06, +0.29]) and, by a smaller and less certain margin,
  than embeddings alone (MRR 0.756; +0.13, CI [+0.00, +0.27]).
- The answers cite a correct technique for **74%** of in-scope questions. **91%** of all
  citations point to a source the model was actually given; the other 9% (4 citations)
  all come from one answer: three invented IDs that don't exist, plus one real ID it
  wasn't given.
- The weak spot is the small 3B model's **caution**: it wrongly says "not covered" for
  **19%** of real questions, often while the right source is in front of it.

All numbers come from files in [`results/`](results/) and are reproduced by `make eval`.

## How it works

```mermaid
flowchart LR
    Q[Question] --> R

    subgraph Offline["Offline (make data index)"]
        S[ATT&CK v20.1 STIX<br/>pinned + sha256] --> I[ingest.py<br/>706 techniques<br/>1,481 chunks]
        I --> D[(Chroma<br/>bge-small embeddings)]
        I --> B[(BM25<br/>keyword index)]
    end

    subgraph Online["Per question"]
        R[retrieve.py<br/>hybrid = RRF of<br/>BM25 + dense] -->|top 5 techniques| C[answer.py<br/>labelled excerpts +<br/>rules: cite, or NOT COVERED]
        C --> L[LLM<br/>Ollama qwen2.5:3b<br/>or Claude]
        L --> A[Answer + citations<br/>+ source links]
    end

    D --> R
    B --> R
    A --> E[eval_answers.py<br/>citation checks +<br/>llama3.1:8b judge]
```

1. **Ingest** ([`ingest.py`](src/attack_rag/ingest.py)) downloads the Enterprise ATT&CK
   v20.1 STIX bundle from `mitre-attack/attack-stix-data`, checks its sha256, and keeps the
   706 live techniques and sub-techniques (revoked and deprecated ones are skipped).
   - **Detection text:** since ATT&CK v18 it is no longer a field on the technique. It
     lives in linked "detection strategy" and "analytic" objects, so ingest follows those
     links. Every technique ends up with detection text.
   - **Chunking:** each technique gets *description* chunks and *detection* chunks. Long
     texts are split between sentences at 400 tokens, counted with the embedding model's
     own tokenizer, because bge-small silently ignores anything after 512 tokens. Ingest
     fails if any chunk would exceed that; the longest is 447 tokens.
   - **Header:** every chunk starts with the same line (ID, name, parent technique,
     tactics, platforms), so each one makes sense on its own.
2. **Index** ([`index.py`](src/attack_rag/index.py)) embeds the chunks with
   `BAAI/bge-small-en-v1.5`, pinned to an exact model commit, into Chroma. The BM25 index
   is cheap to build for about 1,500 chunks, so it is built in memory when needed.
3. **Retrieve** ([`retrieve.py`](src/attack_rag/retrieve.py)): three methods behind one
   interface, `search(question, k) -> top-k techniques`. Each method scores chunks, and a
   technique counts once, with its best chunk.
   - **BM25:** keyword overlap.
   - **Dense:** cosine similarity of embeddings.
   - **Hybrid:** Reciprocal Rank Fusion of the two rankings. It uses ranks only, so the
     two very different score scales never get mixed.
4. **Answer** ([`answer.py`](src/attack_rag/answer.py)) gives the model the top 5
   techniques. Each one contributes its description plus its best-matching chunk,
   labelled `[T1558.003] Kerberoasting (description)`. The rules: use only the excerpts,
   cite IDs after each sentence, and reply `NOT COVERED: <reason>` if the excerpts don't
   answer the question.

No LangChain or other framework: the whole pipeline is about a thousand lines of plain Python.

## Results

### Retrieval (strict = exact technique ID)

Test set, 27 in-scope questions (the 3 out-of-scope ones have nothing to retrieve):

| Method | Recall@1 | Recall@5 | Recall@10 | MRR [95% CI] | Lenient MRR |
|---|---|---|---|---|---|
| BM25 | 0.611 | 0.815 | 0.963 | 0.714 [0.56, 0.85] | 0.747 |
| Dense (bge-small) | 0.611 | 0.889 | 0.963 | 0.756 [0.63, 0.88] | 0.805 |
| **Hybrid (RRF)** | **0.796** | **0.963** | 0.963 | **0.883** [0.78, 0.96] | 0.893 |

Dev set, 18 in-scope questions (used for tuning):

| Method | Recall@1 | Recall@5 | Recall@10 | MRR [95% CI] | Lenient MRR |
|---|---|---|---|---|---|
| BM25 | 0.500 | 0.833 | 0.889 | 0.674 [0.49, 0.85] | 0.722 |
| Dense (bge-small) | 0.444 | 0.694 | 0.694 | 0.588 [0.38, 0.78] | 0.690 |
| **Hybrid (RRF)** | **0.583** | 0.833 | 0.889 | **0.732** [0.54, 0.90] | 0.783 |

Paired bootstrap on the same questions (strict MRR, the metric chosen as primary):

| Comparison | Dev | Test |
|---|---|---|
| Hybrid − BM25 | +0.058 [−0.06, +0.18], not significant | **+0.168** [+0.06, +0.29] |
| Hybrid − Dense | **+0.144** [+0.05, +0.27] | +0.127 [+0.00, +0.27], borderline |

What this supports, and what it doesn't:
- Hybrid is the best single choice: it ranks first on both splits.
- BM25 vs dense can't be ranked: their order flips between dev and test.
- On dev, hybrid and BM25 are tied on Recall@5 (0.833), and hybrid's lenient Recall@5
  (0.833) is slightly below BM25's (0.889).
- With 18 and 27 questions, the intervals are wide.

**Dev tuning (retrieval).** Two variants were tried on dev and both were worse, so the
defaults were kept:

| Dense variant | Dev MRR |
|---|---|
| default (bge query instruction, description + detection chunks) | 0.588 |
| no query instruction | 0.505 |
| description chunks only | 0.493 |

The comparison was run as a one-off on dev and isn't stored in `results/`; the default
is what the saved results use.

### Answers

Answer model: `qwen2.5:3b-instruct` (Ollama, temperature 0, seed 42). Judge:
`llama3.1:8b`, a different model family, so the answer model never grades itself.

| Metric | Dev (20 q) | Test (30 q) |
|---|---|---|
| Citation validity: cited IDs that were in the sources | 1.000 (18/18) | **0.907** (39/43) |
| Citation correctness: in-scope answers citing a gold ID | 0.611 | **0.741** |
| …lenient (parent/child counts) | 0.722 | 0.815 |
| Out-of-scope questions correctly refused | 2/2 | **2/3** |
| In-scope questions wrongly refused | 0.278 | **0.185** |
| Groundedness: answers the judge finds fully supported | 0.846 (11/13) | **0.870** (20/23) |
| Judge agrees with a human (10 test answers) | | **10/10** (9 both yes, 1 both no) |

**Prompt tuning on dev.** Three prompt versions were tried on dev only. The selection rule
was written in code before comparing them
([`select_prompt`](src/attack_rag/eval_answers.py)): highest citation correctness among
versions that refuse every out-of-scope question.

| Prompt | Citation correctness | Wrongly refused | Note |
|---|---|---|---|
| **v1 (selected)** | **0.611** | 0.278 | short rules: cite, or say NOT COVERED |
| v2 | 0.500 | 0.333 | spelled out *when* to answer; the model refused even more |
| v3 | 0.167 | 0.556 | encouraging tone; the model dropped the `T` from IDs (`[1018]`) |

**Can the judge be trusted?** A human (the project owner, not a security expert) checked
10 seeded random test answers against their sources
([`eval/human_check_test.csv`](eval/human_check_test.csv),
[`results/judge_agreement_test.json`](results/judge_agreement_test.json)). The judge gave
the same verdict on **all 10**, including the one answer the human rejected (q33,
failure case 2 below), where the judge quoted the sentence containing the made-up command.

This is encouraging, but weak evidence, for three reasons:
- **Only one negative.** 9 of the 10 answers were supported, so the judge was tested on
  just one "not supported" case.
- **The first two checks were assisted.** The answers were walked through one by one in
  a chat, and for the first two the matching words were highlighted. That was stopped
  so it wouldn't steer the verdicts.
- **One verdict changed on a second look.** The human first passed q33 quickly, then
  changed it to "no" when asked to check each command.

With a 3B model, small wording changes moved results a lot, and not in the expected
direction. `make tune` reproduces this table
([`results/prompt_tuning_dev.json`](results/prompt_tuning_dev.json)).

## Failure cases

1. **Invented technique IDs (test q23).** For "how do attackers break in by exploiting a
   vulnerability in an internet-facing web server?" the model cited `T1190.002`,
   `T1103.001` and `T1044.001`. **None of these exist in ATT&CK.** It also cited
   `T1059.001`, which exists but wasn't in its sources. The right source (`T1190`) *was*
   retrieved. All 4 invalid test citations come from this one answer. This is exactly
   what the citation-validity check is for: the answer reads fluently, and only the
   check shows it is wrong.
2. **One invented detail in an otherwise correct answer (test q33).** Asked how attackers
   change file dates, the answer correctly quoted the two Linux `touch` commands from
   ATT&CK, then added "or `attrib /S /R <filename>` on Windows", which is in no source
   (and `attrib` doesn't change file dates at all). The citation was valid. Both the
   judge and the human marked the answer as not supported, and this is the only such
   case in the 10-answer check. Small, plausible additions like this are the hardest
   errors to spot by eye.
3. **The word "prompt" (dev q42).** "How do attackers get admin rights without the Windows
   *'Do you want to allow this app'* **prompt**?" (gold: `T1548.002` Bypass UAC). Dense
   retrieval ranked **`T1699` Direct Prompt Injection** first. ATT&CK v20 added attacks
   on AI systems, and the embedding matched the word, not the meaning. No method found
   T1548.002 in its top 5 (strict Recall@5 = 0 on this question). Hybrid passed T1699 on to
   the model too (rank 3), and the model refused.
4. **Refusing while holding the answer (dev q26, q28, q34).** In 3 of the 5 wrong refusals
   on dev, the gold technique was in the excerpts. For q26 the model refused because the
   excerpt for SMB/Windows Admin Shares doesn't spell out "C$" and "ADMIN$". A 3B model
   reads too literally. Two prompt rewrites to fix this made it worse (see the tuning
   table).
5. **An out-of-scope question that wasn't refused (test q50).** "What is the difference
   between symmetric and asymmetric encryption?" was answered from the *Encrypted
   Channel* techniques (`T1573.001`, `T1573.002`), and the judge rated it supported. This
   is partly a labelling question: ATT&CK does describe both kinds of encryption, as
   attacker tools. With only 3 out-of-scope test questions, this one answer moves the
   refusal rate from 3/3 to 2/3.
6. **Merging two techniques (found during development, then fixed).** At first, each
   technique contributed only its best-matching chunk. For "how do adversaries use
   Kerberoasting?", that was Kerberoasting's *detection* chunk. The neighbouring AS-REP
   Roasting chunk had the *description*, so the model described AS-REP Roasting under
   Kerberoasting's ID. The citation was "valid" (the ID was in context) but the content
   was wrong. That is why each technique now always contributes its description, with a
   clear label. It is also why validity alone is not enough, and the judge plus the
   human check exist.

Also worth knowing: for dev q45 (AnyDesk) the gold label is `T1219` Remote Access Tools,
but all three methods rank the more specific **`T1219.002`** Remote Desktop Software
first (hybrid finds `T1219` only at rank 5). The label was **not** changed after seeing
results, because that would bias the evaluation. The lenient metric shows the effect
instead.

## How the evaluation works

**Question set** ([`eval/questions.jsonl`](eval/questions.jsonl)): 50 questions, split
dev 20 / test 30, stratified by type and seeded, fixed before any result was seen.
- 5 are easy (they name the technique).
- 21 are paraphrased, deliberately avoiding the technique's name.
- 14 map to sub-techniques.
- 5 have several gold IDs.
- 5 are out of scope.

The labels were drafted by the assistant, then **reviewed one by one by the project
owner**, who corrected one (q26: added `T1570` Lateral Tool Transfer). See
[`eval/REVIEW.md`](eval/REVIEW.md). Gold IDs had to exist in v20.1. Several IDs common
in older material were revoked in v19/v20, e.g. `T1562.001` became **`T1685`** and
`T1070.001` became **`T1685.005`** (new *Defense Impairment* tactic).

**Sub-technique credit.** *Strict* counts only the exact gold ID; it is the primary metric.
*Lenient* also counts a direct parent/child: `T1003` for gold `T1003.001`, or the reverse.
Siblings (`T1003.002` for gold `T1003.001`) never count.

**Retrieval metrics** ([`metrics.py`](src/attack_rag/metrics.py)):
- **Recall@k:** the share of a question's gold IDs found in the top k.
- **MRR:** 1 / rank of the first correct technique.
- **Uncertainty:** 1,000-sample bootstrap CIs, and paired bootstrap tests for method
  differences.
- **Scope:** out-of-scope questions are excluded.

**Answer metrics** ([`eval_answers.py`](src/attack_rag/eval_answers.py)):
- **Citation validity** counts every cited ID, including IDs cited inside refusals.
- **Citation correctness:** a refused in-scope question counts as a miss.
- **Groundedness judge:** sees the labelled excerpts and the answer, but not the
  question. It names an unsupported claim before giving its verdict.
- **Trust in the judge:** to measure how far it can be trusted, a human labelled 10
  seeded random test answers (`export-check`), and `agreement` compares the two.

**Reproducibility.** Every result file records:
- the date and git commit;
- the ATT&CK version and the chunks' sha256;
- the embedding model and its revision;
- every retrieval setting;
- the answer prompt, and the answer and judge models with their configs.

LLM answers are cached on disk, keyed by the model's weights digest and every request
setting, so `make eval` reproduces the saved numbers exactly.

## How to run

Requirements:
- Python 3.11+.
- [Ollama](https://ollama.com) with `qwen2.5:3b-instruct`, plus `llama3.1:8b` for the
  answer judge.
- Optional: an `ANTHROPIC_API_KEY` in `.env` (see `.env.example`). With a key, Claude
  writes the answers and judges them. Without one, everything runs locally for free.

```bash
make setup                         # venv + pinned dependencies
ollama pull qwen2.5:3b-instruct
ollama pull llama3.1:8b            # only for the answer evaluation
make data index                    # download ATT&CK v20.1, chunk, embed

.venv/bin/attack-rag "how do attackers steal credentials from memory?"
make api                           # http://localhost:8000/docs
make eval                          # every number in this README
make test                          # unit tests
```

### Docker

```bash
ollama serve                       # Ollama runs on the host, not in the container
docker compose up --build          # ingest -> index -> API on http://localhost:8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How do attackers dump password hashes from LSASS?"}'
```

- **How the container reaches Ollama:** at `host.docker.internal:11434`. That works on
  Docker Desktop, and `extra_hosts` adds the same name on Linux. On Linux, start Ollama
  with `OLLAMA_HOST=0.0.0.0` so the container can reach it.
- **Image:** the embedding model is baked in, Hugging Face access is switched off at
  runtime, and PyTorch is the CPU-only build.
- **Volumes:** they keep the ATT&CK download, the index and the answer cache.
- **Restarts:** the index is only rebuilt when the chunks or the model change, so a
  restart is quick. On the author's Mac it took about 9 seconds; this wasn't saved to
  `results/`.
- **Same data in Docker:** in a one-off check, the container rebuilt `chunks.jsonl` with
  the same sha256 as on macOS (`0d196116…`, the value in `data/manifest.json`).

## Repository layout

```
src/attack_rag/
  config.py         pinned versions, paths, model names, seeds
  ingest.py         STIX download (sha256-checked), parsing, detection linking, chunking
  index.py          Chroma dense index (+ BM25 tokenizer)
  retrieve.py       BM25 / dense / hybrid behind one Retriever interface
  metrics.py        Recall@k, MRR, strict and lenient matching
  eval_retrieval.py retrieval evaluation with bootstrap CIs and paired tests
  providers.py      Ollama / Anthropic + on-disk answer cache
  answer.py         grounded answers with inline citations, versioned prompts
  eval_answers.py   citation, refusal and groundedness metrics; judge; human check
  api.py, cli.py    FastAPI /ask and the attack-rag command
eval/               questions.jsonl (labels), REVIEW.md (label review), human_check_test.csv
results/            every metric file and every generated answer
data/               techniques.jsonl, chunks.jsonl, manifest.json (raw STIX is downloaded)
tests/              unit tests: STIX parsing, retrieval, metrics, bootstrap, answers, API
```

## Limitations

- **Small evaluation set.** 20 dev and 30 test questions (18 and 27 in scope, 2 and 3 out
  of scope) give wide intervals. One answer moves the test out-of-scope refusal rate by
  33 points. Only two comparisons have intervals clearly above zero: hybrid − BM25 on
  test and hybrid − dense on dev. The answer metrics have no intervals at all.
- **Labels have one author and one reviewer.** They were checked by a person, but one
  person, and some questions honestly fit more than one technique (q45, q50).
- **The judge is an 8B local model**, and the 10-answer human check is small: it contained
  only one unsupported answer. It shows rough trust in the judge, not a precise accuracy.
- **A small answer model.** A 3B model reads instructions too literally and refuses too
  often. A larger model (Claude is built in as a provider) would likely do better, but
  wasn't evaluated here.
- **Questions were written by the author, not real users**, and in English only. Real
  queries (typos, product names, log lines) would be harder.
- **ATT&CK only.** The assistant knows techniques, not threat-actor groups, software or
  current events; questions about those are out of scope by design.
- **Pretraining overlap.** Qwen has likely seen ATT&CK text during training. The
  citation-validity check exists partly because of this (it caught the invented IDs).
- **Reproducibility across hardware.** Embeddings were computed on Apple MPS and in a
  Linux container. In a one-off check the chunks were byte-identical across the two, but
  tiny floating-point differences in embeddings could in principle change near-tied
  rankings. The saved results come from the Mac.
- **Not production-hardened.** The API shares one pipeline across threads and has no
  authentication or rate limiting. It is a demo endpoint.

Every step was reviewed by an AI code reviewer (a Claude subagent) before it was
committed. Several fixes came from those reviews: zero-score BM25 hits polluting the
hybrid ranking, chunks over the token limit, the Kerberoasting merge, and making the
prompt-tuning table reproducible.

## License

The code is released under the [MIT License](LICENSE).
The ATT&CK data in `data/` comes from MITRE ATT&CK® (v20.1) and is used under the
[ATT&CK Terms of Use](https://attack.mitre.org/resources/legal-and-branding/terms-of-use/):
© 2026 The MITRE Corporation. This work is reproduced and distributed with the permission
of The MITRE Corporation. MITRE ATT&CK and ATT&CK are registered trademarks of The MITRE
Corporation.
