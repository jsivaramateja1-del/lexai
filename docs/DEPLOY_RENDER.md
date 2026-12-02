# Deploying on Render (and why not Vercel)

## The short version

| Host | Works? | Why |
| --- | --- | --- |
| **Render** (Docker web service) | yes | a real container with a long-running process and WebSocket support |
| Railway, Fly.io, any Docker host | yes | same reason |
| Streamlit Community Cloud | yes | built for exactly this |
| **Vercel** | **no** | serverless functions wake per request and die; Streamlit needs a process that holds a WebSocket open for the whole session |
| Netlify | no | same reason as Vercel |

Vercel is the right host for `landing/index.html` — a static page. It is the wrong host for `app.py`,
which is a server. Any guide that says otherwise is deploying a static export, not the assistant.

## What is already prepared in the repository

| File | Purpose |
| --- | --- |
| `Dockerfile` | CPU-only torch, model downloaded at build time, index built at build time |
| `render.yaml` | the blueprint: Docker runtime, health check, ten environment variables |
| `.dockerignore` | keeps `.env`, `chroma_db/`, the query log and `.git` out of the image |
| `src/config.py` | reads settings from the environment, so Render's variables are all it needs |

Two details in the Dockerfile matter more than they look. The model is downloaded **during the
build**, not at runtime, so a cold start does not wait for 471 MB. And the index is built **during
the build**, so the first visitor does not wait for 629 chunks to be embedded. Both live inside the
image; the container's filesystem is otherwise wiped on every deploy.

## Deploy it

1. Push the repository (already done — `Dockerfile` and `render.yaml` are in it).
2. In Render: **New → Blueprint**, point at `jsivaramateja1-del/lexai`. It reads `render.yaml`.
3. When prompted, paste `SARVAM_API_KEY`. Leave `LLM_ENABLED=true` for a working demo, or set it to
   `false` to serve quote mode for free.
4. Deploy. The first build takes 8–15 minutes — most of it downloading torch and the model.
5. Check three things once it is live:
   - the sidebar reads **629 chunks** (the build-time index survived);
   - "can I patent software" answers with Section 3(k), page 10;
   - "what is the trademark fee for a small enterprise" is refused.

## The memory catch — read this before choosing a plan

| Component | Rough RAM |
| --- | --- |
| torch (CPU wheel) + Python | 250–350 MB |
| embedding model loaded (471 MB on disk) | 400–500 MB |
| ChromaDB + Streamlit + the app | 150–250 MB |
| **Total while answering** | **~1 GB, peaking higher during ingest** |

Render's **free** instance gives 512 MB, so the container will be killed while loading the model.
Use **Starter (2 GB)** — about $7/month, and it can be destroyed after your review.

### If you must stay free

Two levers, in order of effect:

1. **Smaller embedding model.** Set `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2` (about
   90 MB instead of 471 MB, English-only). You must then rebuild the index — the Dockerfile does it
   automatically — and re-sweep `MAX_DISTANCE`, because a different model produces a different score
   scale. Expect slightly weaker recall on legal phrasing.
2. **Drop torch entirely** by moving embeddings to an API. That removes ~300 MB but adds a
   per-query cost and a network dependency, and it contradicts the "local embeddings, no per-query
   cost" design decision — say so if you do it.

Even then, 512 MB is tight. The honest recommendation is Starter for the demo week, then destroy it.

## After it deploys

- Put the URL in `landing/index.html` (the hero button currently points at the repository) and in
  the README, so the static page and the live app are visibly one product.
- Render free/starter instances sleep after inactivity; the first request after a nap takes 30–60 s
  because the model reloads. Say this before your demo rather than being surprised by it.
- `analytics/queries.csv` is on ephemeral storage: it survives while the instance runs and is lost
  on redeploy. That is why the dashboard is built from a local run, not from the hosted app.
- Keep `LLM_ENABLED=true` only while you need it. Anyone with the URL can spend your Sarvam credits,
  because there is no authentication.

## Verifying the image without Render

If Docker is available locally:

```bash
docker build -t lexai .
docker run --rm -p 8501:8501 --env-file .env lexai
```

Then open `http://localhost:8501`. A build that succeeds locally will succeed on Render; the only
difference is that Render injects `$PORT` and the environment variables from the blueprint.
