"""Measure faithfulness: is each claim in an answer supported by the passage it cites?

    python -m scripts.faithfulness            # 39 questions, ~₹1 of API calls
    python -m scripts.faithfulness --limit 8  # quick sample

Citation *presence* is cheap to measure and says almost nothing: a model can cite page 10 and then
write something page 10 does not say. This script checks the harder property. For every sentence in
an answer, it collects the pages cited in that sentence, looks up those passages, and asks what
fraction of the sentence's content words actually appear in them.

    coverage >= 0.50  -> supported
    coverage <  0.50  -> unsupported (the sentence claims more than its citation contains)

It is a lexical proxy, not an entailment model. It catches invented specifics — numbers, section
numbers, defined terms — and it will not catch a fluent paraphrase that inverts the meaning. Say
that when you report the number.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "eval" / "faithfulness.csv"
SUPPORT_THRESHOLD = 0.5

# Sentences that talk about the documents rather than about the law. The prompt explicitly
# allows a caveat ("if a part of the question has no support, say so in your own sentence") and
# requires a fixed refusal sentence, so these make no claim that can be faithful or unfaithful.
# Scoring them as unsupported penalised the system for correct behaviour: every disclaimer
# scored 0.00 to 0.25 by construction.
_DISCLAIMER = re.compile(
    r"(provided documents do not|passages? (?:do|does) not|do(?:es)? not cover"
    r"|not covered by (?:these|the|those)|cannot answer|can only answer from"
    r"|no support in the|documents are silent|not addressed (?:in|by) the (?:documents|passages)"
    r"|does not (?:define|address|state))",
    re.IGNORECASE,
)


# Sentences that talk about the passages instead of the law: "However, the passages describe its
# contents and functions." Measured on the committed run, this scored 0.0 coverage against a page
# it never claims anything about, so it cannot be faithful or unfaithful - only noise.
_META = re.compile(
    r"^\s*(?:however,?\s*)?(?:the\s+)?(?:passages?|documents?|context)\s+"
    r"(?:describe[sd]?|states?|stated|lists?|mentioned|mentions?|shows?|contain(?:s|ed)?|"
    r"indicate[sd]?|says?|say)\b",
    re.IGNORECASE,
)


def is_disclaimer(sentence: str) -> bool:
    return bool(_DISCLAIMER.search(sentence or "") or _META.search(sentence or ""))

STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "is", "are", "was", "were", "and", "or", "for", "on",
    "that", "this", "these", "those", "it", "its", "as", "by", "with", "from", "at", "be",
    "been", "being", "which", "who", "whom", "what", "when", "where", "how", "not", "no",
    "may", "can", "will", "shall", "must", "would", "could", "should", "if", "then", "than",
    "also", "such", "any", "all", "under", "over", "into", "about", "their", "there", "they",
}

_CITATION = re.compile(r"p\.\s?(\d+)")
# The full form carries the document too. Reading it is what stops a citation being checked
# against the wrong Act: the first retrieved passage is often not the one the model cites.
_CITATION_FULL = re.compile(
    r"(?P<doc>[A-Za-z0-9_\-]+\.pdf)\s*[,;]?\s*p\.\s?(?P<page>\d+)", re.IGNORECASE
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def sentences(answer: str) -> list[str]:
    """Split an answer into sentences, keeping the citation brackets.

    The brackets are how a sentence declares which page supports it, so they stay; they are
    removed later when the sentence's own words are compared with the evidence.
    """
    parts = [part.strip() for part in _SENTENCE.split(answer or "") if part.strip()]
    return [part for part in parts if len(part.split()) >= 4]


def cited_pages(sentence: str, original_answer: str) -> list[int]:
    """Pages cited in this sentence; falls back to the whole answer's citations."""
    pages = [int(match) for match in _CITATION.findall(sentence)]
    if pages:
        return sorted(set(pages))
    return sorted({int(match) for match in _CITATION.findall(original_answer)})


def cited_refs(sentence: str, original_answer: str,
               default_doc: str = "") -> list[tuple[str, int]]:
    """(document, page) pairs cited by a sentence, falling back to the whole answer.

    The document matters. Before this existed, every citation was resolved against the first
    retrieved passage's document, so an answer citing the Trade Marks Act while the Patents Act
    was the top hit scored zero support for a correct sentence.
    """
    refs = [(match.group("doc"), int(match.group("page")))
            for match in _CITATION_FULL.finditer(sentence)]
    if not refs:
        refs = [(match.group("doc"), int(match.group("page")))
                for match in _CITATION_FULL.finditer(original_answer)]
    if not refs:
        # older or partial citation style: page numbers only
        pages = cited_pages(sentence, original_answer)
        return [(default_doc, page) for page in pages]
    return sorted(set(refs))


def _stem(word: str) -> str:
    """Crude suffix stripping, applied to both sides so the comparison stays symmetric.

    A lexical proxy that treats "registered", "registration" and "registers" as three
    unrelated words marks true statements unsupported. This is not lemmatisation; it only
    removes the endings that differ between a statute's noun and a question's verb.
    """
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break
    # "registration" reduces to "registr" while "registered" reduces to "regist"; dropping the
    # final r after a t makes the noun and the verb converge without touching ordinary words.
    if word.endswith("tr") and len(word) > 5:
        word = word[:-1]
    return word


def content_words(text: str, stem: bool = True) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", (text or "").lower())
    kept = [word for word in words if word not in STOPWORDS]
    return {_stem(word) for word in kept} if stem else set(kept)


def coverage(sentence: str, evidence_text: str, stem: bool = True) -> float:
    """Fraction of the sentence's content words that appear in the cited evidence."""
    claimed = content_words(re.sub(r"\[[^\]]*\]", " ", sentence), stem=stem)
    if not claimed:
        return 1.0
    evidence = content_words(evidence_text, stem=stem)
    return len(claimed & evidence) / len(claimed)


def missing_tokens(sentence: str, evidence_text: str, stem: bool = False) -> list[str]:
    """The claimed words the evidence does not contain, for the --dump report."""
    claimed = content_words(re.sub(r"\[[^\]]*\]", " ", sentence), stem=stem)
    evidence = content_words(evidence_text, stem=stem)
    return sorted(claimed - evidence)


_PAGE_CACHE: dict[str, list[str]] = {}


def page_text(source: str, page: int) -> str:
    """Full text of a page in the corpus, cached per document.

    The model cites a page; the retrieved passage is only a window of it. Judging a claim
    against the window alone marks true statements unsupported whenever the model read the
    rest of the page.
    """
    import pymupdf

    from src.config import DATA_DIR

    if source not in _PAGE_CACHE:
        path = Path(DATA_DIR) / source
        _PAGE_CACHE[source] = [p.get_text() for p in pymupdf.open(path)] if path.exists() else []
    pages = _PAGE_CACHE[source]
    raw = pages[page - 1] if 0 < page <= len(pages) else ""
    # PDF text breaks words across lines ("collec-\ntive") and uses curly quotes; both
    # make a correct sentence look unsupported.
    raw = re.sub(r"-\s*\n\s*", "", raw)
    return raw.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')


def evaluate_one(result: dict, use_full_page: bool = True, legacy: bool = False) -> dict:
    """Score one pipeline result: sentence-level support and the worst sentence."""
    answer = result.get("answer", "")
    by_page = {hit["page"]: hit["text"] for hit in result.get("passages", [])}
    source = next((hit.get("source", "") for hit in result.get("passages", [])), "")
    scored = []
    disclaimers = 0
    for sentence in sentences(answer):
        if not legacy and is_disclaimer(sentence):
            disclaimers += 1
            continue
        refs = cited_refs(sentence, answer, default_doc=source)
        pages = [page for _, page in refs]
        if use_full_page and source:
            evidence = " ".join(page_text(doc or source, page) for doc, page in refs)
        else:
            evidence = " ".join(by_page.get(page, "") for page in pages)
        value = coverage(sentence, evidence, stem=not legacy) if evidence else 0.0
        scored.append({"sentence": sentence, "pages": pages, "coverage": round(value, 3),
                       "supported": value >= SUPPORT_THRESHOLD})
    if not scored:
        return {"sentences": 0, "supported": 0, "rate": None, "worst": None,
                "disclaimers": disclaimers}
    supported = sum(1 for row in scored if row["supported"])
    worst = min(scored, key=lambda row: row["coverage"])
    return {"sentences": len(scored), "supported": supported,
            "rate": supported / len(scored), "worst": worst,
            "disclaimers": disclaimers}


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure answer faithfulness against cited passages")
    parser.add_argument("--limit", type=int, default=0, help="only the first N answerable questions")
    parser.add_argument("--threshold", type=float, default=SUPPORT_THRESHOLD)
    parser.add_argument("--legacy", action="store_true",
                        help="score the old way: count disclaimers, no stemming, and print both")
    parser.add_argument("--dump", action="store_true",
                        help="print every sentence with its pages, coverage and missing words")
    args = parser.parse_args()

    from src import config
    from src.pipeline import answer_question

    if not config.LLM_ENABLED:
        sys.exit(
            "Faithfulness needs real answers, so LLM_ENABLED must be true and an API key must be set.\n"
            "Quote mode returns the passages themselves, which would score 100% by construction."
        )

    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    answerable = [row for row in questions if row.get("answerable")]
    if args.limit:
        answerable = answerable[: args.limit]

    rows, rates, legacy_rates = [], [], []
    for item in answerable:
        result = answer_question(item["question"])
        if result["mode"] == "no_answer":
            rows.append({"id": item["id"], "question": item["question"], "sentences": 0,
                         "supported": 0, "rate": "", "worst_coverage": "", "worst_sentence": "",
                         "disclaimers_excluded": 0, "note": "refused"})
            print(f"{item['id']}  refused")
            continue
        scored = evaluate_one(result, legacy=args.legacy)
        if args.legacy:
            modern = evaluate_one(result, legacy=False)
            if modern["rate"] is not None:
                legacy_rates.append(modern["rate"])
        if args.dump:
            print(f"\n--- {item['id']}: {item['question']}")
            for sentence in sentences(result.get("answer", "")):
                refs = cited_refs(sentence, result.get("answer", ""),
                                  default_doc=(result.get("passages") or [{}])[0].get("source", ""))
                evidence = " ".join(page_text(doc or (result.get("passages") or [{}])[0].get("source", ""), page)
                                    for doc, page in refs)
                value = coverage(sentence, evidence, stem=not args.legacy) if evidence else 0.0
                tag = "excluded" if (not args.legacy and is_disclaimer(sentence)) else f"{value:.3f}"
                missing = missing_tokens(sentence, evidence)[:8] if evidence else []
                pages = ",".join(str(page) for _, page in refs) or "none"
                print(f"  [{tag:>8}] p.{pages:<8} {sentence[:150]}")
                if missing and tag != "excluded":
                    print(f"             missing: {', '.join(missing)}")
        rows.append({
            "id": item["id"], "question": item["question"],
            "sentences": scored["sentences"], "supported": scored["supported"],
            "rate": round(scored["rate"], 3) if scored["rate"] is not None else "",
            "worst_coverage": scored["worst"]["coverage"] if scored["worst"] else "",
            "worst_sentence": (scored["worst"]["sentence"][:120] if scored["worst"] else ""),
            "disclaimers_excluded": scored.get("disclaimers", 0),
            "note": "",
        })
        if scored["rate"] is not None:
            rates.append(scored["rate"])
        print(f"{item['id']}  {scored['supported']}/{scored['sentences']} sentences supported")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 54)
    if rates:
        print(f"questions scored        {len(rates)}")
        print(f"mean sentence support   {100 * statistics.mean(rates):.1f}%")
        print(f"median                  {100 * statistics.median(rates):.1f}%")
        print(f"fully supported answers {sum(1 for r in rates if r == 1.0)}/{len(rates)}")
    excluded = sum(row.get("disclaimers_excluded", 0) or 0 for row in rows)
    if excluded:
        print(f"disclaimers set aside   {excluded} (no claim about the law)")
    if args.legacy and legacy_rates:
        print(f"legacy mean             {100 * statistics.mean(legacy_rates):.1f}%  "
              f"(disclaimers counted, no stemming) over {len(legacy_rates)} questions")
        print(f"current mean            {100 * statistics.mean(rates):.1f}%  "
              f"(disclaimers and meta sentences set aside) over {len(rates)} questions")
    print(f"per-sentence detail     {OUT.relative_to(ROOT)}")
    print("lexical proxy: catches invented specifics, not inverted meaning")


if __name__ == "__main__":
    main()
