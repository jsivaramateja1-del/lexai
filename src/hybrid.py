"""Hybrid retrieval: keyword evidence beside vector similarity.

Why this exists
---------------
Dense vectors are good at meaning and bad at exactness. Ask "can I patent
software" and the vector search returns pages about patent applications, because
the *topic* is patents. Ask for the exact statutory phrase "computer programme
per se" and it still returns the wrong page, because a 900-character chunk full
of a dozen other clauses has a diluted vector.

A keyword index has the opposite bias: it is blind to meaning, precise about
words. The phrase "computer programme per se" appears on exactly one page of the
Act, and a term-frequency index finds it instantly.

So this module does two things:

1. `keyword_search` - a TF-IDF index over the stored chunks, rebuilt whenever the
   collection size changes.
2. `fuse` - Reciprocal Rank Fusion, which merges two ranked lists without
   pretending their scores are comparable. RRF uses ranks, not scores, so a
   cosine distance and a TF-IDF weight never have to be put on one scale.

Plus `lexical_evidence`, a guard: if a retrieved passage literally contains the
statutory wording the user's question maps to, that is stronger evidence than a
mediocre cosine score, and the pipeline is allowed to accept it.
"""

from __future__ import annotations

import re
from functools import lru_cache

from src import config

_TOKEN = re.compile(r"[a-z][a-z-]+")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "of", "in", "on", "at",
    "to", "for", "from", "by", "with", "about", "and", "or", "but", "if", "then",
    "than", "that", "this", "these", "those", "what", "which", "who", "when",
    "where", "why", "how", "do", "does", "did", "can", "could", "should",
    "would", "will", "shall", "may", "i", "we", "you", "it", "they", "my",
    "our", "your", "there", "here", "any", "some", "all", "not", "no", "yes",
    "please", "tell", "explain", "mean", "means", "according", "india", "indian",
}


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS and len(t) > 2]


# --------------------------------------------------------------------- tf-idf
@lru_cache(maxsize=4)
def _build_index(signature: tuple[int, str]):
    """Fit a TF-IDF index over the corpus. Cached; rebuilt when the corpus changes.

    `signature` is (chunk count, first chunk id) - cheap to compute and enough to
    notice that the collection was rebuilt.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    from src import retriever

    collection = retriever.get_collection()
    data = collection.get(include=["documents", "metadatas"])
    texts = data["documents"]
    ids = data["ids"]
    metas = data["metadatas"]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=None,         # "per" is a term of art here: "computer programme per se"
        ngram_range=(1, 3),      # trigrams matter: "computer programme per se"
        sublinear_tf=True,
        min_df=1,
        token_pattern=r"[a-z][a-z-]+",
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix, ids, texts, metas


_HEADING_INDEX = {}


def _build_heading_index(signature: tuple[int, str]):
    """TF-IDF over section headings only.

    A question like "what is a compulsory licence?" should reach the section *called*
    "Compulsory licences" rather than a page that mentions the phrase in passing. Body text
    cannot make that distinction; a heading can. Chunks whose page carries no heading are
    excluded, so the index is empty for a document without section titles.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    from src import retriever

    collection = retriever.get_collection()
    data = collection.get(include=["documents", "metadatas"])
    rows = []
    for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        heading = (meta or {}).get("section") or ""
        if heading:
            rows.append((chunk_id, text, meta, heading))
    if not rows:
        return None

    vectorizer = TfidfVectorizer(lowercase=True, stop_words=None, ngram_range=(1, 3),
                                 sublinear_tf=True, min_df=1, token_pattern=r"[a-z][a-z-]+")
    matrix = vectorizer.fit_transform([row[3] for row in rows])
    return vectorizer, matrix, rows


def heading_search(question: str, top_n: int = 12) -> list[dict]:
    """Rank chunks by the similarity of their page's section heading to the question."""
    signature = _signature()
    if signature is None:
        return []
    if _HEADING_INDEX.get("signature") != signature:
        built = _build_heading_index(signature)
        _HEADING_INDEX.clear()
        _HEADING_INDEX.update(signature=signature, data=built)
    built = _HEADING_INDEX.get("data")
    if not built:
        return []

    vectorizer, matrix, rows = built
    query = vectorizer.transform([question])
    scores = (matrix @ query.T).toarray().ravel()
    ranked = scores.argsort()[::-1][: top_n * 3]

    hits, seen_pages = [], set()
    for position in ranked:
        if scores[position] <= 0:
            continue
        chunk_id, text, meta, heading = rows[position]
        key = ((meta or {}).get("source"), (meta or {}).get("page"))
        if key in seen_pages:          # one hit per page: the heading is a page-level signal
            continue
        seen_pages.add(key)
        hits.append({
            "chunk_id": chunk_id,
            "text": text,
            "source": (meta or {}).get("source", "unknown"),
            "page": int((meta or {}).get("page", 0)),
            "section": heading,
            "heading_score": float(scores[position]),
            "matched_by": "heading",
        })
        if len(hits) >= top_n:
            break
    return hits


def _signature() -> tuple[int, str] | None:
    from src import retriever

    collection = retriever.get_collection()
    count = collection.count()
    if count == 0:
        return None
    first = collection.get(limit=1, include=[])["ids"]
    return (count, first[0] if first else "")


def keyword_search(question: str, top_n: int = 12) -> list[dict]:
    """Rank chunks by TF-IDF similarity to the question. Empty if no corpus."""
    signature = _signature()
    if signature is None:
        return []

    vectorizer, matrix, ids, texts, metas = _build_index(signature)
    query = vectorizer.transform([question])
    scores = (matrix @ query.T).toarray().ravel()

    ranked = scores.argsort()[::-1][:top_n]
    hits = []
    for position in ranked:
        if scores[position] <= 0:
            continue
        hits.append(
            {
                "chunk_id": ids[position],
                "text": texts[position],
                "source": metas[position].get("source", "unknown"),
                "page": int(metas[position].get("page", 0)),
                "keyword_score": float(scores[position]),
            }
        )
    return hits


# ----------------------------------------------------------------------- fusion
def fuse(vector_hits: list[dict], keyword_hits: list[dict], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion of two ranked lists.

    RRF adds 1/(k + rank) per list, so an item ranked first in both lists wins,
    and an item that appears in only one list still surfaces. Scores from the two
    systems are never compared, which is the whole point.
    """
    merged: dict[str, dict] = {}
    for hits, label in ((vector_hits, "vector"), (keyword_hits, "keyword")):
        for rank, hit in enumerate(hits, start=1):
            entry = merged.setdefault(hit["chunk_id"], dict(hit, sources=set(), rrf=0.0))
            entry["rrf"] += 1.0 / (k + rank)
            entry["sources"].add(label)
            # keep the richer fields whichever list supplied them
            for field in ("text", "source", "page", "distance", "score", "keyword_score"):
                if field in hit and field not in entry:
                    entry[field] = hit[field]

    fused = sorted(merged.values(), key=lambda item: item["rrf"], reverse=True)
    for item in fused:
        item["matched_by"] = "+".join(sorted(item.pop("sources")))
        item["rrf"] = round(item["rrf"], 5)
    return fused


# Two-word phrases that are a section's own name. Verbatim containment of one of these is
# decisive evidence, so they bypass the three-word rule that otherwise keeps ordinary
# vocabulary ("trade mark", "renewal fee") from promoting half the statute.
STATUTORY_BIGRAMS = {
    "compulsory licence",
    "compulsory license",
    "passing off",
    "prior art",
    "patent agent",
    "patent office",
    "collective mark",
    "convention application",
    "divisional application",
    "anticipation by previous publication",
    # verified against the statutes: each appears on the page that answers the question.
    # "renewal fee" is deliberately absent: a test pins the rule that a two-word phrase like
    # it stays non-decisive, and the question it would help already retrieves page 30.
    "exclusive right",          # Patents Act p.28 — what a patent grants
    "deceptively similar",      # Trade Marks Act p.9, 14, 29 — the infringement test
    "notice of opposition",     # Trade Marks Act p.12 — how registration is opposed
}


def is_statutory_bigram(phrase: str) -> bool:
    return " ".join((phrase or "").lower().split()) in STATUTORY_BIGRAMS


def phrase_frequency(phrase: str) -> int:
    """How many indexed chunks contain this phrase verbatim."""
    signature = _signature()
    if signature is None:
        return 0
    _, _, _, texts, _ = _build_index(signature)
    needle = " ".join((phrase or "").lower().split())
    return sum(1 for text in texts if needle in " ".join(text.lower().split()))


# A phrase that appears in more chunks than this is ordinary statutory vocabulary, and
# containing it says nothing about which page answers the question. Above the cutoff the
# passage has to earn acceptance on distance instead.
RARE_PHRASE_CHUNKS = 6


def fuse_many(lists: list[tuple[list[dict], str]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion over two or more ranked lists.

    RRF adds 1/(k + rank) per list, so an item ranked first in several lists wins and an item
    found by only one still surfaces. Scores from different rankers are never compared.
    """
    merged: dict[str, dict] = {}
    for hits, label in lists:
        for rank, hit in enumerate(hits, start=1):
            entry = merged.setdefault(hit["chunk_id"], dict(hit, sources=set(), rrf=0.0))
            entry["rrf"] += 1.0 / (k + rank)
            entry["sources"].add(label)
            for field in ("text", "source", "page", "section", "distance", "score",
                          "keyword_score", "heading_score"):
                if field in hit and field not in entry:
                    entry[field] = hit[field]

    fused = sorted(merged.values(), key=lambda item: item["rrf"], reverse=True)
    for item in fused:
        item["matched_by"] = "+".join(sorted(item.pop("sources")))
        item["rrf"] = round(item["rrf"], 5)
    return fused


def prefer_exact_phrase(fused: list[dict], query: str, min_words: int = 3) -> list[dict]:
    """Float chunks that contain the query verbatim to the top, order preserved.

    Reciprocal Rank Fusion is rank-based and therefore blind to the difference
    between "matches the phrase" and "sits near it in vector space". For a legal
    search that difference is the whole answer, so exact containment gets a tier
    of its own. Short queries are skipped: "trade mark" would match everywhere.
    """
    needle = " ".join(query.lower().split())
    if len(needle.split()) < min_words and not is_statutory_bigram(needle):
        return fused
    exact = [item for item in fused if needle in " ".join(item.get("text", "").lower().split())]
    if not exact:
        return fused
    rest = [item for item in fused if item not in exact]
    for item in exact:
        item["matched_by"] = f"{item['matched_by']}+phrase"
    return exact + rest


def focus_snippet(text: str, needles: list[str], width: int = 320) -> str:
    """A window of `text` centred on the phrase that made it relevant.

    A chunk can be 900 characters and the matching clause can sit at the end, so
    showing the opening lines makes a correct citation look wrong. This shows the
    words the user is checking for.
    """
    flat = " ".join(text.split())
    lowered = flat.lower()
    for needle in needles:
        needle = " ".join((needle or "").lower().split())
        if not needle:
            continue
        position = lowered.find(needle)
        if position == -1:
            continue
        start = max(0, position - width // 2)
        end = min(len(flat), position + len(needle) + width // 2)
        prefix = "… " if start > 0 else ""
        suffix = " …" if end < len(flat) else ""
        return f"{prefix}{flat[start:end]}{suffix}"
    return flat[: width + 120] + (" …" if len(flat) > width + 120 else "")


# ------------------------------------------------------------- lexical evidence
def lexical_evidence(text: str, phrases: list[str], question: str,
                     min_coverage: float = 0.75) -> float:
    """How strongly a passage matches the question lexically, 0.0 to 1.0.

    Two signals:
      - a statutory phrase the question maps to appears verbatim (strongest)
      - a large share of the question's content words appear in the passage

    Returns 1.0 for a verbatim statutory phrase, otherwise the coverage ratio,
    capped at 0.9 so a verbatim match always outranks partial coverage.
    """
    haystack = text.lower()
    for phrase in phrases:
        if phrase and phrase.lower() in haystack:
            return 1.0

    words = tokens(question)
    if not words:
        return 0.0
    present = sum(1 for word in words if word in haystack)
    return min(0.9, present / len(words))


def accept_level(
    hit: dict,
    question: str,
    phrases: list[str],
    attempt_query: str | None = None,
) -> int:
    """How good is this hit?  2 = strong, 1 = provisional, 0 = reject.

    Strong means: the passage contains the statutory phrase the question maps to,
    or the cosine distance is comfortably under the threshold. Provisional means
    it merely passes. The distinction is what stops a borderline page from ending
    the search before a better query has been tried.
    """
    if hit is None:
        return 0

    if config.LEXICAL_ACCEPT:
        haystack = " ".join(hit.get("text", "").lower().split())
        # Candidates for "the passage contains the wording we searched for": the
        # glossary phrase the question maps to, the question itself, and the
        # search phrasing that produced this hit. That last one matters: the agent
        # may have rewritten "how long does a patent last" as "TERM OF PATENT",
        # and if the passage contains that phrasing verbatim, the match is exact
        # even though the original question shares no words with it.
        candidates = list(phrases)
        candidates.append(question)
        if attempt_query:
            candidates.append(attempt_query)
        for candidate in candidates:
            needle = " ".join((candidate or "").lower().split()).strip(" ?.!,")
            # Short phrasing ("trade mark", "renewal fee") is ordinary vocabulary
            # and appears across the whole statute. Only specific, multi-word
            # phrasing is decisive.
            words_in_needle = len(needle.split())
            decisive = words_in_needle >= 3 or is_statutory_bigram(needle)
            if not decisive and words_in_needle == 2:
                # A two-word phrase may certify only when it names the section the chunk came
                # from: "Renewal fee" as a heading is decisive, "renewal fee" in body text is
                # ordinary vocabulary. Needs the section metadata written at ingest.
                heading = " ".join((hit.get("section") or "").lower().split())
                decisive = bool(heading) and needle in heading
            if decisive and needle in haystack:
                # ...and only when the phrase is specific. "certification trade mark" appears
                # in 20 chunks and "compulsory licence" in 15, so containment alone was
                # certifying pages that merely mention the term.
                if phrase_frequency(needle) <= RARE_PHRASE_CHUNKS:
                    return 2

    distance = hit.get("distance")
    if distance is None:
        return 0
    if distance <= config.STRONG_DISTANCE:
        return 2
    if distance <= config.MAX_DISTANCE:
        return 1
    return 0


def should_accept(hit: dict, question: str, phrases: list[str],
                  attempt_query: str | None = None) -> bool:
    """The relevance guard, with lexical evidence allowed to rescue a weak score.

    Semantic similarity is the default test. A verbatim statutory phrase is
    accepted as well, because exact wording in a legal document is stronger
    evidence than a mediocre cosine score - and this is precisely the case that
    pure vector search gets wrong.
    """
    return accept_level(hit, question, phrases, attempt_query) >= 1
