"""Tests for the faithfulness proxy: sentence splitting, citations and coverage."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.faithfulness import (  # noqa: E402
    content_words, coverage, cited_pages, evaluate_one, sentences,
)

ANSWER = ("The Act excludes a computer programme per se [Passage 1 - Patents_Act_1970.pdf, p.10]. "
          "Registration lasts ten years and may be renewed [Passage 2 - Trade_Marks_Act_1999.pdf, p.13].")


def test_sentences_keep_the_citation_brackets():
    parts = sentences(ANSWER)
    assert len(parts) == 2
    assert "p.10" in parts[0]        # the bracket declares the supporting page


def test_cited_pages_reads_the_passage_markers():
    assert cited_pages(sentences(ANSWER)[0], ANSWER) == [10]
    assert cited_pages(sentences(ANSWER)[1], ANSWER) == [13]


def test_content_words_drop_stopwords():
    words = content_words("the patent is granted for twenty years")
    assert "patent" in words and "twenty" in words
    assert "the" not in words and "for" not in words


def test_coverage_is_one_when_every_claim_word_appears():
    sentence = "The registration is for ten years"
    evidence = "the registration of a trade mark shall be for a period of ten years"
    assert coverage(sentence, evidence) == 1.0


def test_coverage_falls_when_the_answer_invents_a_detail():
    sentence = "The registration lasts fifteen years and costs five thousand rupees"
    evidence = "the registration of a trade mark shall be for a period of ten years"
    assert coverage(sentence, evidence) < 0.5


def test_evaluate_one_flags_the_unsupported_sentence():
    result = {
        "answer": ("Registration lasts ten years [p.13]. "
                   "A surcharge of five thousand rupees applies to late renewal [p.13]."),
        "passages": [{"page": 13, "text": "the registration shall be for a period of ten years"}],
    }
    scored = evaluate_one(result)
    assert scored["sentences"] == 2
    assert scored["supported"] == 1
    assert scored["worst"]["coverage"] < 0.5


def test_evidence_comes_from_the_whole_cited_page(tmp_path, monkeypatch):
    """A claim supported elsewhere on the cited page must not be marked unsupported."""
    import scripts.faithfulness as faith
    from src import config

    # a two-page fake corpus
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Term of patent: twenty years from the date of filing.")
    path = tmp_path / "fake.pdf"
    doc.save(path)
    doc.close()

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    faith._PAGE_CACHE.clear()

    result = {
        "answer": "A patent lasts twenty years from the date of filing [p.1].",
        "passages": [{"page": 1, "source": "fake.pdf",
                      "text": "unrelated text from the retrieved window"}],
    }
    scored = faith.evaluate_one(result)
    assert scored["supported"] == 1
    assert scored["rate"] == 1.0
