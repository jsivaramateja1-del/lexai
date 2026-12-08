# LexAI

**Project title:** LexAI — a source-cited answer assistant for Indian intellectual property law
**Problem statement:** #4, IP-SAKTI Sahayak (CDS208 Emerging Tools and Applications)
**Student:** Jogiparthi Venkata Audi Siva Rama Teja · **Roll / PRN:** 250200278
**Team:** solo project (written approval obtained)
**Live application:** <https://audi-lex-ai.streamlit.app>

**Individual contribution (all of it, as a solo submission):** requirements analysis and problem
selection; corpus sourcing and version control of the statutes; the ingestion and chunking pipeline;
embedding and vector storage; hybrid retrieval with rank fusion; the three-level relevance guard; the
bounded agentic retry loop; prompt design and the citation contract; the Streamlit interface and its
theme system; the query log and analytics; the 39-question evaluation, the threshold sweep and the
faithfulness measurement; 78 unit tests and a 41-check system drive; documentation and deployment.

A source-cited AI assistant for Indian intellectual property information. Ask a question in
plain language; the assistant retrieves the relevant passages from official IP documents and
answers **only** from them, citing the document name and page.

> **General information, not legal advice.** This prototype retrieves and quotes public
> documents. For a specific case, consult a registered patent or trademark agent.

## Quick start (5 minutes, from a fresh clone)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate  on macOS/Linux
pip install -r requirements.txt
copy .env.example .env           # then paste your Sarvam API key into .env
python -m scripts.ingest --reset # builds the index from data/documents (about 60 s)
streamlit run app.py
```

The index and both statutes ship with this repository, so `ingest` is only needed after changing
documents or the embedding model. With no API key the app still runs, in quote mode: it returns the
retrieved passages instead of a written answer.

Verify the installation in one command: `python -m scripts.check_all`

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
   app.py (Streamlit)  +  analytics/queries.csv -> Power BI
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
| `notes/` | Learning notes and code walkthrough |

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
python tests/selfdrive.py        # whole system, real PDF, 41 checks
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
| The Copyright Act, 1957 (as amended) | — | — | to be added |
| IP office examination guidelines | — | — | to be added |

Amendments matter: an answer grounded in a superseded text is still wrong. Each document's
version and download date will be recorded in `data/documents/SOURCES.md`.

## Measured results

Real numbers from the current build, one statute (Patents Act, 1970, as amended to 01-08-2024):

| Measure | Value |
| --- | --- |
| Pages extracted | 120 (two statutes) |
| Chunks indexed | 629 (900 characters, 150 overlap, page-scoped, word-aligned) |
| Embedding model | paraphrase-multilingual-MiniLM-L12-v2, local, 384 dimensions |
| Rebuild time | ~22 s |
| Refusal threshold | cosine distance 0.40, chosen by sweeping a 39-question evaluation set |
| Unit tests | 66 passing, plus a smoke check and a 41-check system test drive |
| Cost per answered question | roughly 2 paise at introductory Sarvam pricing |
| Retrieval hit@5 | 79.4% on 34 answerable questions |
| Top-1 correct | 44.1% — several questions have three valid pages |
| Citations present | 100% of answered questions |
| Refusal on off-topic questions | 3 of 5 |
| Faithfulness | 84.1% mean sentence support; 17 of 29 answers fully supported |

Full figures, the threshold sweep and what is *not* measured are printed by `python -m scripts.run_eval`.

Chunks are cut at clause, sentence or word boundaries, never mid-word: an exact phrase like
"computer programme per se" is the legal meaning, so a split inside it destroys the evidence.
A forward-progress guard keeps overlapping splits from emitting ever-shorter fragments.

A chunk-size experiment (450/80, 900/150, 1400/200 against four fixed questions) chose the
900/150 setting: it was the only configuration that returned the correct page for both
answerable questions. The highest similarity score in that experiment belonged to a wrong
answer, which is why scores are used to rank candidates, never to certify them.

## Evaluation

`eval/questions.json` holds 39 questions across two statutes: 34 answerable and 5 that are not
(trademark fee amounts, copyright term, designs, trade secrets, US filing fees). Expected pages were
derived by searching the PDF for each section's wording, not chosen from what the system
returned — otherwise the set would only measure agreement with itself.

```bash
python -m scripts.run_eval          # quote mode: free, no API calls
python -m scripts.run_eval --llm    # real answers, roughly 2 paise per question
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

## Interface

`app.py` is a designed Streamlit interface rather than default chrome: a branded header with
live status chips, source cards showing page, similarity and distance, a panel showing each
retrieval attempt the agent made, feedback buttons wired to the query log, and example
questions on an empty screen. All styling is CSS injected at runtime — no build step, nothing
to install.

## Status

Working end to end on one statute: ingestion, retrieval, agentic retry, grounded answers with
page-level citations, refusal, Streamlit UI, landing page and query logging. Remaining: a 20-30
question evaluation set, two more statutes, and the Power BI dashboard.

Built for CDS208 problem statement #4 at Sai University.
