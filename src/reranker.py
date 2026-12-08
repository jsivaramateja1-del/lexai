"""Optional cross-encoder reranking of the fused candidates.

A cross-encoder reads the question and a passage together, which is more accurate than comparing
two independent embeddings, and much slower. It is therefore off by default: the app is deployed on
a 1 GB host where the extra model matters.

If the model cannot be loaded - no torch, no disk, no network - every function here returns its
input unchanged, so retrieval degrades to its previous behaviour rather than failing.
"""

from __future__ import annotations

from src.config import RERANKER_MODEL

_MODEL = None
_FAILED = False


def available() -> bool:
    """True when a cross-encoder is loaded and usable."""
    _load()
    return _MODEL is not None


def _load():
    global _MODEL, _FAILED
    if _MODEL is not None or _FAILED:
        return
    try:
        from sentence_transformers import CrossEncoder

        _MODEL = CrossEncoder(RERANKER_MODEL)
    except Exception:                                            # noqa: BLE001
        _FAILED = True
        _MODEL = None


def rerank(question: str, hits: list[dict], top_k: int = 5) -> list[dict]:
    """Reorder the fused candidates by cross-encoder score; return at most top_k."""
    if not hits:
        return hits
    _load()
    if _MODEL is None:
        return hits[:top_k]

    pairs = [(question, hit.get("text", "")) for hit in hits]
    try:
        scores = _MODEL.predict(pairs)
    except Exception:                                            # noqa: BLE001
        return hits[:top_k]

    for hit, score in zip(hits, scores):
        hit["rerank_score"] = float(score)
    ordered = sorted(hits, key=lambda item: item.get("rerank_score", 0.0), reverse=True)
    return ordered[:top_k]
