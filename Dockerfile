# LexAI — container image for a long-running host (Render, Railway, Fly, any Docker host).
#
# Two things make this image deployable rather than merely buildable:
#   1. the embedding model is downloaded at BUILD time, so a cold start does not pull 471 MB;
#   2. the vector index is built at BUILD time, so the first visitor does not wait for it.
# Both live in the image, not on the ephemeral filesystem a container gets at runtime.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# curl is only for the health check; build-essential covers any wheel that needs compiling.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch first: the default wheel bundles CUDA and is several GB larger.
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY . .

# Bake the model and the index into the image.
RUN python -c "from src.embedder import embedding_dimension as d; print('model ready, dims =', d())"

# Build the index only if the image does not already carry a committed one.
RUN python - <<'EOF'
from src import retriever
if retriever.stats()["chunks"] == 0:
    from src.config import DATA_DIR
    from src.ingestor import ingest_folder
    print("no committed index - building one now")
    retriever.add_chunks(ingest_folder(DATA_DIR))
print("index ready:", retriever.stats()["chunks"], "chunks")
EOF

EXPOSE 8501

# Hosts inject $PORT; 8501 is the local default.
CMD streamlit run app.py \
    --server.port ${PORT:-8501} \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
