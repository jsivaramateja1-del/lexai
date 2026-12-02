# Submission checklist

**Live application:** <https://audi-lex-ai.streamlit.app>
**Deployed settings:** Streamlit Community Cloud · Python 3.14 · `MAX_DISTANCE=0.35` · LLM answers on


Everything to do, in order, with the exact values to paste. Tick as you go.

---

## A. Before you deploy — one command that must run on your machine

The index is committed on purpose so a host starts with 629 chunks instead of embedding them. Build
it once, locally, and commit it:

```bash
.venv\Scripts\python -m scripts.ingest --reset
git add -A
git commit -m "chore: commit the built index so deployments start fast"
git push
```

Check it is really there before deploying — this must print a size, not an error:

```bash
git ls-files chroma_db | head
```

If it prints nothing, the folder is still ignored and the host will rebuild at boot (slower, but it
still works).

---

## B. Deploy on Streamlit Community Cloud

Chosen over Render because it is free, purpose-built for Streamlit, and needs no Docker knowledge.
Render remains the fallback in `docs/DEPLOY_RENDER.md` if this runs out of memory.

### B1. Create the app

Go to **share.streamlit.io** → sign in with GitHub → **Create app** → **Deploy a public app from GitHub**.

| Field | Value to paste |
| --- | --- |
| Repository | `jsivaramateja1-del/lexai` |
| Branch | `main` |
| Main file path | `app.py` |
| App URL | anything available, e.g. `lexai-ip-assistant` |
| Advanced settings → Python version | **3.11** (not 3.13 — wheels for torch are unreliable there) |

### B2. Secrets — paste this into **Advanced settings → Secrets**

```toml
SARVAM_API_KEY = "paste-your-key-here"
SARVAM_API_URL = "https://api.sarvam.ai/v1/chat/completions"
SARVAM_MODEL = "sarvam-105b-conversations"
LLM_ENABLED = "true"
MAX_DISTANCE = "0.40"
STRONG_DISTANCE = "0.28"
TOP_K = "5"
AGENT_ENABLED = "true"
MAX_ATTEMPTS = "4"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

`src/config.py` copies these into the environment at import, which is how the app finds them —
Streamlit Cloud has no `.env` file.

### B3. If it runs out of memory

The free tier gives about 1 GB and the multilingual model plus torch is close to that. If the app
dies on start, change one secret and rebuild:

```toml
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

Then re-ingest locally with that model set in `.env`, commit the new `chroma_db`, and push. Note in
your report that you traded multilingual embeddings for a working deployment — that is a defensible
engineering decision, stated honestly.

---

## C. Verify the live app — three checks, in this order

| Check | What to do | Pass looks like |
| --- | --- | --- |
| 1. Index survived | open the app, look at the sidebar | **629 chunks indexed** |
| 2. It answers | ask `can I patent software` | Section 3(k), page 10, trace shows the statutory attempt |
| 3. It refuses | ask `what is the trademark fee for a small enterprise` | "The provided documents do not cover this" |

If check 1 shows 0 chunks, the committed index did not ship — run section A again.
If check 2 shows a refusal, `MAX_DISTANCE` in secrets is wrong; it must be `0.40`.
If check 3 answers, the threshold is too loose; confirm the secrets were saved and the app rebuilt.

---

## D. Point the front door at it

In `landing/index.html`, replace both repository links in the hero with the live URL, then push.
The static page and the app must read as one product:

```html
<a class="btn" href="https://YOUR-APP.streamlit.app" target="_blank" rel="noopener">Open the assistant</a>
```

Also add the URL to the top of `README.md`.

---

## E. What to submit

| Item | Where it is |
| --- | --- |
| Proposal (name, PRN, problem statement, stack, modules) | `docs/PROPOSAL_DRAFT.md` |
| Live application | the Streamlit Cloud URL |
| Source code | `github.com/jsivaramateja1-del/lexai` |
| Project report | `LexAI-project-report.docx` / `.pdf` |
| Technical walkthrough | `LexAI-technical-walkthrough.pdf` |
| Build log | `LexAI-build-log.pdf` |
| Slides | `docs/final-deck.html` (exports to PPTX/PDF from the download button) |
| Demo video | record from `docs/DEMO_SCRIPT.md` |
| Measured results | `docs/RESULTS.md` |

---

## F. Two things to say before anyone asks

**On memory.** "Session state keeps the conversation within a visit, and follow-up questions are
resolved against the previous turn before retrieval. Durable per-user history would need
authentication and a database, which is listed as future work."

**On the free tier.** "The instance sleeps when idle, so the first request after a nap takes 30–60
seconds while the model reloads. The index itself is committed, so nothing is re-embedded."

---

## G. After submission

- Set `LLM_ENABLED = "false"` in the app's secrets to stop spending credits, or delete the app.
- Keep the repository public: it is the portfolio artefact, and the README carries the numbers.
