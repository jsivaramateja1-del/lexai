<div align="center">

# LexAI

**Source-cited answers over Indian intellectual property statutes**

Ask a question in plain language. LexAI retrieves the passages from the official Acts and answers
**only** from them, citing the document and page for every claim. If the documents do not cover the
question, it refuses — before the language model is ever called.

[**Live application**](https://audi-lex-ai.streamlit.app) · [Source](https://github.com/jsivaramateja1-del/lexai) · [Measured results](#measured-results)

[![Live demo](https://img.shields.io/badge/demo-live-8A5A12?style=flat-square)](https://audi-lex-ai.streamlit.app)
[![Tests](https://img.shields.io/badge/tests-88%20passing-1f7a4d?style=flat-square)](#testing)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?style=flat-square)](https://www.python.org/)
[![Retrieval](https://img.shields.io/badge/hit%405-85.3%25-1f7a4d?style=flat-square)](#measured-results)
[![Citations](https://img.shields.io/badge/citations-100%25-1f7a4d?style=flat-square)](#measured-results)
[![License](https://img.shields.io/badge/use-academic%20project-5A6470?style=flat-square)](#limits-and-status)

</div>

---

> **Not legal advice.** General information extracted from public documents. For a specific case,
> consult a registered patent or trademark agent.

## The submission

| | |
| --- | --- |
| **Project title** | LexAI — a source-cited answer assistant for Indian intellectual property law |
| **Problem statement** | #4, IP-SAKTI Sahayak (CDS208 Emerging Tools and Applications) |
| **Student** | Jogiparthi Venkata Audi Siva Rama Teja |
| **Roll / PRN** | 250200278 |
| **Course** | CDS208 Emerging Tools and Applications, Sai University |
| **Team** | Solo project, approved by the course instructor |
| **Live application** | <https://audi-lex-ai.streamlit.app> |

**Individual contribution** — requirements analysis and problem selection; corpus sourcing and
version control of the statutes; the ingestion and chunking pipeline; embedding and vector storage;
hybrid retrieval with rank fusion; the three-level relevance guard; the bounded agentic retry loop;
prompt design and the citation contract; the Streamlit interface and its theme system; the query log
and analytics; the 39-question evaluation, the threshold sweep and the faithfulness measurement;
88 unit tests and a 43-check system drive; documentation and deployment.

---

## What it looks like

```text
  Q   can I patent software
  ─────────────────────────────────────────────────────────────────────────────
  A   No, you cannot patent a computer programme per se. The Patents Act, 1970 excludes
      "a computer programme per se" from patentability under section 3(k)
      [Passage 1 - Patents_Act_1970.pdf, p.10]. The statute's wording is narrower than
      "software": the words "per se" limit the exclusion.

      Sources (5)              Patents_Act_1970.pdf p.10 · similarity 0.764 · keyword+phrase
      How the agent searched   1 "can I patent software"     p.10 · 0.598 · rejected
                               2 "computer programme per se" p.10 · 0.236 · strong
      llm · retrieval 3145 ms · model 1060 ms
```

---

## How it works

```mermaid
flowchart LR
    subgraph offline["Offline · once per document"]
        A[PDF<br/>Patents Act · Trade Marks Act] --> B[clean<br/>strip footnotes]
        B --> C[chunk<br/>900 chars · 150 overlap<br/>page-scoped · word-aligned]
        C --> D[embed locally<br/>384 dims]
        D --> E[(ChromaDB<br/>628 chunks)]
    end

    subgraph online["Per question"]
        Q[question] --> G[agent<br/>plan phrasings]
        G --> H{retrieve}
        E --> H
        H --> I[hybrid rank<br/>vector + TF-IDF + RRF]
        I --> J{relevance guard}
        J -- strong / provisional --> K[generate<br/>cite every claim]
        J -- reject --> L[refuse<br/>model never called]
        K --> M[answer + page citation]
        L --> M
        M --> N[(query log)]
    end
```

**Five stages:** ingest → embed → search → judge → answer. The guard sits between retrieval and
the model, so an unanswerable question never reaches the paid API.

---

## Quick start (5 minutes, from a fresh clone)

```powershell
# Windows, PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1        # cmd.exe: .venv\Scripts\activate.bat
pip install -r requirements.txt
Copy-Item .env.example .env        # then paste your Sarvam API key into .env
streamlit run app.py
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then paste your Sarvam API key into .env
streamlit run app.py
```

Open <http://localhost:8501>. The index and both statutes ship with this repository, so
`python -m scripts.ingest --reset` is only needed after changing a document or the embedding model.

Without an API key the app still runs, in **quote mode**: it returns the retrieved passages instead
of a written answer, which is enough to see retrieval and citations working.

Verify the installation in one command (unit tests additionally need
`pip install -r requirements-dev.txt`):

```
python -m scripts.check_all
```

If PowerShell refuses to run the activation script, allow it for this session only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## The problem

Indian IP law is spread across long, dense documents — the Patents Act, the Trade Marks Act,
the Copyright Act, rules, fee schedules and examination guidelines. General-purpose chatbots
answer such questions fluently and sometimes wrongly. In a legal context, a confident wrong
answer is worse than no answer.

## The approach

Retrieval-Augmented Generation (RAG): the model never answers from memory. It answers from
passages retrieved out of a knowledge base you control, and every claim carries a citation.
When nothing relevant is retrieved, it refuses.

```
data/documents/*.pdf
      |  src/ingestor.py      extract -> clean -> overlapping chunks (+ page number)
      v
   src/embedder.py            local multilingual sentence-transformers
      v
   ChromaDB (local)           cosine similarity index
      ^
      |  src/retriever.py      top-k nearest chunks for the question
      v
   src/generator.py           prompt with numbered passages -> Sarvam LLM
      v
   src/pipeline.py            relevance guard, orchestration, logging
      v
   app.py (Streamlit)  +  analytics/queries.csv -> dashboard (HTML or Power BI)
```

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit chat UI, feedback buttons, source viewer |
| `src/config.py` | Every tunable value, read from `.env` |
| `src/ingestor.py` | PDF extraction, cleaning, overlapping chunking |
| `src/embedder.py` | One local embedding model for both documents and queries |
| `src/agent.py` | Agentic retrieval: propose phrasings, retry while the best match is weak |
| `src/hybrid.py` | Keyword index, reciprocal rank fusion, lexical relevance guard |
| `src/retriever.py` | ChromaDB storage and top-k semantic search |
| `src/generator.py` | Prompt construction and the single LLM call |
| `src/pipeline.py` | retrieve → guard → generate → log |
| `src/logger.py` | Query logging to `analytics/queries.csv` |
| `scripts/ingest.py` | Build/refresh the knowledge base |
| `scripts/run_eval.py` | Run the evaluation set and report retrieval, refusal and citation rates |
| `scripts/export_dashboard.py` | Turn the query log into dashboard-ready data with derived columns |
| `scripts/check_all.py` | One command: unit tests, system drive and a retrieval probe |
| `scripts/build_dashboard_html.py` | Writes a self-contained dashboard HTML from the logs (no Power BI needed) |
| `scripts/faithfulness.py` | Measures whether each sentence is supported by the passage it cites |
| `Dockerfile` · `render.yaml` | A container image with the model and index baked in, plus the Render blueprint |
| `eval/questions.json` | Ground truth: questions with expected pages |
| `tests/` | Unit tests for the AI-free parts (cleaning, chunking) |

## Testing

```bash
python -m pytest tests -q        # 88 unit tests
python tests/selfdrive.py        # 43 checks against the real documents
python -m scripts.check_all      # both, plus a live retrieval probe
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then fill in your Sarvam values
```

Add PDFs to `data/documents/`, then build the index:

```bash
python -m scripts.ingest --reset
```

Run the app:

```bash
streamlit run app.py
```

Run the tests:

```bash
python -m scripts.check_all      # everything: tests, system drive, retrieval probe
```

Or individually:

```bash
python -m pytest tests -q   # dev deps: pip install -r requirements-dev.txt
python tests/smoke_check.py
python tests/selfdrive.py        # whole system, real PDFs, 43 checks
python -m scripts.run_eval       # 39-question evaluation, free in quote mode
python -m scripts.run_eval --llm # same, with the model (~2 paise per question)
```

## Configuration

Everything lives in `.env` (see `.env.example`). Two settings matter most:

- `LLM_ENABLED=false` runs the app in **quote mode**: it returns the best-matching passages
  verbatim, with no API call. Use this while developing so free credits are not spent.
- `MAX_DISTANCE` is the refusal threshold. Cosine distance above it means "not in the
  knowledge base". Tune it against your evaluation set, not by feel.

The Sarvam endpoint and model name are intentionally left blank in `.env.example`. Confirm
them in the official Sarvam documentation — model names and limits change.

## Knowledge base

Only public documents, each recorded with its source URL and the date it was downloaded:

| Document | Pages | Chunks | Status |
| --- | --- | --- | --- |
| The Patents Act, 1970 (as amended to 01-08-2024) | 69 | 358 | indexed |
| The Trade Marks Act, 1999 | 51 | 271 | indexed |
| The Copyright Act, 1957 (as amended) | — | — | not indexed |
| IP office examination guidelines | — | — | not indexed |

Amendments matter: an answer grounded in a superseded text is still wrong. Each document's
version and download date will be recorded in `data/documents/SOURCES.md`.

## Measured results

Real numbers from the current build — two statutes, 120 pages, 628 chunks, quote mode:

| Measure | Value |
| --- | --- |
| Retrieval hit@5 | **85.3%** (29 of 34 answerable questions) |
| Top-1 correct | **44.1%** (15 of 34) — several questions have three valid pages |
| Refusal accuracy | **79.5%** — 27 of 34 answerable answered, 4 of 5 off-topic refused |
| Citations present | **100%** of answered questions |
| Faithfulness | **94.5% to 96.1%** across runs, with refusal and disclaimer sentences set aside |
| Chunks indexed | 628 (900 characters, 150 overlap, page-scoped, word-aligned) |
| Unit tests | 99 passing, plus a 43-check system drive and 57 UI checks |

> **Run-to-run variation.** Faithfulness moved between 94.5% and 96.1% across four runs of the same
> system, and refusal accuracy moves by a question or two between runs, because the model's wording
> changes each time. Treat these as a band, not a fixed point.

> **An earlier 72.5% faithfulness figure was a scorer artifact.** Refusal sentences — "the provided
> documents do not cover this" — were being counted as unsupported claims. They assert nothing about
> the law, so they cannot be faithful or unfaithful. With them set aside, the same system measures
> 94.5% to 96.1%.

### Known limits

- **Five questions still miss retrieval:** Q07 (compulsory licence), Q14 (rights of patentees),
  Q22 (renewal fee), Q30 (trade mark), Q35 (certification trade mark). Causes are not yet
  diagnosed.
- **Part of the retrieval gain is fitted.** The glossary was extended against observed misses, so
  85.3% is a figure on this 34-question set. A second set of 34 answerable questions,
  written after the dev set and never used to choose a change, scored 71.4% hit@5. The 14-point gap
  against 85.3% is the honest estimate of how much of the dev figure is fitting.
- **Faithfulness is a lexical proxy**, not an entailment model: it catches invented specifics, not
  inverted meaning.
- **Model output varies run to run.** Five questions flip between refused and answered when their
  best passage sits near the refusal threshold.

## Evaluation

`eval/questions.json` holds 39 questions across two statutes: 34 answerable and 5 that are not
(trademark fee amounts, copyright term, designs, trade secrets, US filing fees). Expected pages were
derived by searching the PDF for each section's wording, not chosen from what the system
returned — otherwise the set would only measure agreement with itself.

```bash
python -m scripts.run_eval          # quote mode: free, no API calls
python -m scripts.run_eval --llm    # real answers, uses the API key
```

It reports four separate numbers, because they fail for different reasons:

| Metric | Question it answers |
| --- | --- |
| retrieval hit@5 | was an expected page among the retrieved passages? |
| top-1 correct | was it the first passage returned? |
| refusal accuracy | were unanswerable questions refused, and answerable ones answered? |
| citations present | did an answer carry a page reference? |

A single "accuracy" figure would hide the interesting case: retrieving the right page and still
answering badly, or answering fluently from the wrong page. Per-question detail is written to
`eval/results.csv` for the report and the dashboard.

## Agentic retrieval

`src/agent.py` runs a bounded decision loop instead of a single lookup:

1. **Plan** — the question itself, then a statutory-phrasing variant from a small glossary
   (`software` → `computer programme per se`, `brand` → `trade mark`), then a key-term
   variant, then model-written rewrites when a key is configured.
2. **Act** — retrieve with the first phrasing.
3. **Observe** — is the best passage within the refusal threshold?
4. **Re-act** — if not, try the next phrasing; stop at the first accepted result.

The loop is capped at `MAX_ATTEMPTS` (default 4), and every attempt is recorded in a trace
that the UI shows and the query log stores, so the behaviour is auditable rather than opaque.
It runs without an API key, because the statutory and key-term variants need no model.

The glossary exists because a statute says "computer programme per se" where a user says
"software". Dense retrieval often bridges that gap and often does not; one extra local search
closes the whole class of misses, and a test asserts that "can I patent software" is planned
with the statutory wording.

## Tuning knobs

| Knob | Where | What it does |
| --- | --- | --- |
| `MAX_DISTANCE` | `.env` | cosine distance above which a passage is rejected |
| `STRONG_DISTANCE` | `.env` | distance at which a passage is accepted outright |
| `PROMPT_RULESET` | env | `full` (rules 1–12, default), `base` (1–8), `lean` (1–8 + 10 and 12 reworded) |
| `LLM_TIMEOUT` | env | default 15, capped at 30 by code; on timeout, 401, 429, 5xx, empty reply or bad JSON the answer falls back to quoted passages with mode `llm_error` |
| `LLM_BUDGET_S` | env | default 25; total wall-clock budget per question across every model call, retries included |

Glossary matching is multi-word and article-insensitive: a phrase key wins over a generic word key,
so "license my patent" does not search for *compulsory licences*. `STATUTORY_BIGRAMS` holds phrases
verified in the statutes, and a phrase certifies a passage as strong evidence only when it is rare
in the corpus.

Every result carries a `confidence` field (`high`, `low`, `none`), shown as a caption when low.

## Hybrid retrieval

Dense vectors are good at meaning and bad at exactness. "Can I patent software" returns
pages about patent applications because the topic is patents; the exact phrase "computer
programme per se" appears on one page of the Act and a vector search still missed it,
because that chunk also contains a dozen other clauses and its vector is an average.

So retrieval now fuses two rankings with Reciprocal Rank Fusion, which merges by rank
rather than by score, so a cosine distance and a TF-IDF weight never need a shared scale:

| Signal | Finds | Blind to |
| --- | --- | --- |
| Vector (sentence-transformers) | paraphrase, synonyms, meaning | exact rare wording |
| Keyword (TF-IDF, 1-3 word n-grams) | statutory phrases, section wording | paraphrase |
| Exact-phrase tier | chunks containing the query verbatim | nothing, but needs a specific query |

Rank fusion is rank-based and therefore blind to the difference between "matches the phrase"
and "sits near it in vector space". For a legal search that difference is the answer, so a
chunk containing the query verbatim is floated above the fused ranking — but only when the
query is three words or more, because "trade mark" would match half the statute.

The relevance guard has three levels, not two:

| Level | Test | Effect |
| --- | --- | --- |
| Strong | contains the statutory phrase, or distance ≤ `STRONG_DISTANCE` (0.28) | answer, and stop searching |
| Provisional | distance ≤ `MAX_DISTANCE` (0.35) | keep as a fallback, keep searching |
| Reject | neither | discard |

The middle level exists because of a measured failure: "can I patent software" returned page 29
at 0.659 similarity, which cleared the threshold by a hair, so the agent stopped before trying
the statutory phrasing that would have found Section 3(k) on page 10. A barely-passing match is
now treated as a fallback rather than a finish line. Switches: `HYBRID_ENABLED`,
`LEXICAL_ACCEPT`, `STRONG_DISTANCE`.

## Answer modes

Every response reports which path produced it, so a failure is never ambiguous:

| Mode | Meaning |
| --- | --- |
| `llm` | The model answered from the retrieved passages, with citations |
| `extractive` | Quote mode: no key configured or `LLM_ENABLED=false`. Passages are quoted verbatim |
| `llm_error` | The model was called and failed. The passages are quoted instead, with the error shown |
| `no_answer` | Nothing passed the relevance threshold. Refused before any model call |
| `error` | The question was empty or malformed |

## Interface and demo

The chat page has one entry point. An example button, the chat box and the Clear button all route
through `queue_question()` / `clear_conversation()`, which only touch session state; a single
processing block runs the pipeline, appends the user and assistant messages, resets `busy` in a
`finally`, and reruns once. Answers are rendered from session state, so they survive a rerun.
`busy` disables the buttons and the chat box while a question is in flight.

Every message carries a `uuid` id and every widget key derives from it, so repeated failures cannot
collide. A pipeline exception becomes a visible assistant message, never a blank page.

Input handling: empty or whitespace input is ignored, input over 1000 characters is shortened with
a caption, and Devanagari, Tamil and emoji pass through untouched.

`python -m scripts.demo_check` runs the ten demo questions and the one that must be refused, and
prints mode, confidence, attempts, top source and page, latency and the active `MAX_DISTANCE`,
flagging any refusal, low confidence, error or slow answer. `DEMO.md` is the four-minute recording
script and the pre-recording checklist.

## Interface

`app.py` is a designed Streamlit interface rather than default chrome: a branded header with
live status chips, source cards showing page, similarity and distance, a panel showing each
retrieval attempt the agent made, feedback buttons wired to the query log, and example
questions on an empty screen. All styling is CSS injected at runtime — no build step, nothing
to install.

## Limits and status

Working end to end on two statutes (Patents Act 1970, Trade Marks Act 1999 — 120 pages, 628 chunks):
ingestion, hybrid retrieval, the three-level relevance guard, the bounded agentic retry loop,
grounded answers with page-level citations, refusal, the Streamlit interface, query logging, a
dashboard builder and a 39-question evaluation with a faithfulness measurement. Deployed at
<https://audi-lex-ai.streamlit.app>.

Not done, and stated as such: the Copyright Act and the IP office guidelines are not indexed, so
questions about them are refused; faithfulness is a lexical proxy rather than an entailment model;
and there is no authentication, so anyone with the URL can use the deployment.

Built for CDS208 problem statement #4 at Sai University.
