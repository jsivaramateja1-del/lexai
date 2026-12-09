"""Tests for the pipeline's decision paths.

The four outcomes a question can have are tested here without a model, without a
network and without touching the query log:

    no_answer   - nothing close enough, refuse
    extractive  - quote mode (no key, or LLM disabled)
    llm         - the model answered
    llm_error   - the model was called and failed
"""

import src.pipeline as pipeline


def _stub_evidence(accepted: bool, score: float = 0.8):
    def collect(question, top_k=None, use_llm=True):
        hits = [
            {"chunk_id": "a", "text": "Section 3 text", "source": "a.pdf",
             "page": 10, "distance": 1 - score, "score": score}
        ]
        return {
            "hits": hits,
            "accepted": accepted,
            "strong": accepted,          # a stub strong match, so the retry path is exercised
            "trace": [{"step": 1, "query": question, "source": "original",
                       "top_score": score, "top_page": 10, "level": 2 if accepted else 0,
                       "accepted": accepted}],
        }

    return collect


def _no_log(monkeypatch):
    monkeypatch.setattr(pipeline, "log_query", lambda row: None)


def test_refuses_when_no_evidence_is_accepted(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(False, 0.4))
    result = pipeline.answer_question("what is the trademark fee for a small enterprise")
    assert result["mode"] == "no_answer"
    assert "do not cover" in result["answer"]


def test_quote_mode_when_no_model_is_configured(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(True))
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: False)
    result = pipeline.answer_question("what is not patentable")
    assert result["mode"] == "extractive"
    assert result["sources"][0]["page"] == 10


def test_llm_mode_when_the_model_answers(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(True))
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: True)
    monkeypatch.setattr(
        pipeline.generator, "call_llm",
        lambda messages, retries=2, **kwargs: {"text": "Frivolous inventions are not patentable.",
                                     "latency_s": 0.4, "error": ""},
    )
    result = pipeline.answer_question("what is not patentable")
    assert result["mode"] == "llm"
    assert result["answer"].startswith("Frivolous")
    assert result["llm_ms"] == 400


def test_model_failure_is_reported_distinctly(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(True))
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: True)
    monkeypatch.setattr(
        pipeline.generator, "call_llm",
        lambda messages, retries=2, **kwargs: {"text": "", "latency_s": 1.0, "error": "HTTP 403"},
    )
    result = pipeline.answer_question("what is not patentable")
    assert result["mode"] == "llm_error"
    assert "HTTP 403" in result["error"]
    assert "source passages" in result["answer"]


def test_every_result_carries_the_agent_trace(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(True))
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: False)
    result = pipeline.answer_question("what is not patentable")
    assert result["trace"] and result["trace"][0]["step"] == 1
    assert "original" in result["trace_text"]


def test_empty_question_is_rejected_before_any_work(monkeypatch):
    _no_log(monkeypatch)
    result = pipeline.answer_question("   ")
    assert result["mode"] == "error"


def test_pipeline_trusts_the_agents_lexical_acceptance(monkeypatch):
    """A weak cosine score plus a statutory phrase must still be answered."""
    _no_log(monkeypatch)
    weak = {"chunk_id": "a", "text": "(k) a computer programme per se", "source": "a.pdf",
            "page": 10, "distance": 0.66, "score": 0.34}
    monkeypatch.setattr(
        pipeline.agent, "collect_evidence",
        lambda question, top_k=None, use_llm=True: {
            "hits": [weak], "accepted": True, "strong": True,
            "trace": [{"step": 1, "query": question, "source": "original",
                       "top_score": 0.34, "top_page": 10, "level": 2, "accepted": True}],
        },
    )
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: False)
    result = pipeline.answer_question("can I patent software")
    assert result["mode"] == "extractive"      # answered, not refused
    assert result["sources"][0]["page"] == 10


def test_system_prompt_forbids_appending_the_refusal_to_an_answer():
    """Observed in the running app: a correct answer followed by the refusal sentence."""
    from src.generator import SYSTEM_PROMPT

    flat = " ".join(SYSTEM_PROMPT.split())          # the prompt is line-wrapped
    assert "Never append the refusal sentence" in flat
    assert "answer that part" in flat
    assert "cannot answer the question at all" in flat
    assert "Keep statutory qualifiers exactly" in flat
    assert "never claim the documents are silent about a point" in flat
    assert "Never refuse merely because the user" in flat


def test_context_numbers_every_passage_so_citations_are_checkable():
    from src.generator import build_context

    hits = [
        {"text": "first", "source": "a.pdf", "page": 1},
        {"text": "second", "source": "b.pdf", "page": 7},
    ]
    context = build_context(hits)
    assert "[Passage 1] Source: a.pdf, page 1" in context
    assert "[Passage 2] Source: b.pdf, page 7" in context


def test_a_refusal_is_retried_once_when_the_evidence_is_strong(monkeypatch):
    """Observed: strong lexical evidence, model still said 'documents do not cover this'."""
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(True))
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: True)

    calls = {"n": 0}

    def call_llm(messages, retries=2, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"text": "The provided documents do not cover this.", "latency_s": 0.2, "error": ""}
        return {"text": "Computer programmes per se are excluded [p.10].", "latency_s": 0.2, "error": ""}

    monkeypatch.setattr(pipeline.generator, "call_llm", call_llm)
    result = pipeline.answer_question("can I patent software")
    assert calls["n"] == 2
    assert result["mode"] == "llm"
    assert "excluded" in result["answer"]


def test_the_retry_is_not_repeated_forever(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(True))
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: True)
    calls = {"n": 0}

    def call_llm(messages, retries=2, **kwargs):
        calls["n"] += 1
        return {"text": "The provided documents do not cover this.", "latency_s": 0.1, "error": ""}

    monkeypatch.setattr(pipeline.generator, "call_llm", call_llm)
    result = pipeline.answer_question("can I patent software")
    assert calls["n"] == 2                       # one corrective attempt, no loop
    assert result["mode"] == "no_answer"         # a refusal in words is a refusal


def test_a_refusal_in_words_is_not_counted_as_an_answer(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(True))
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: True)
    monkeypatch.setattr(
        pipeline.generator, "call_llm",
        lambda messages, retries=2, **kwargs: {
            "text": "The provided documents do not cover this. I can only answer from the ingested IP documents.",
            "latency_s": 0.2, "error": ""},
    )
    result = pipeline.answer_question("what is the trademark fee for a small enterprise")
    assert result["mode"] == "no_answer"


def test_retrieval_uses_the_resolved_followup(monkeypatch):
    """The search query is expanded; the model is still asked the user's own words."""
    _no_log(monkeypatch)
    seen = {}

    def collect(question, top_k=None, use_llm=True):
        seen["search"] = question
        return _stub_evidence(True)(question, top_k=top_k, use_llm=use_llm)

    monkeypatch.setattr(pipeline.agent, "collect_evidence", collect)
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: False)

    history = [{"role": "user", "content": "can I patent software"}]
    result = pipeline.answer_question("what about algorithms?", history=history)

    assert "algorithm" in seen["search"].lower()
    assert result["question"] == "what about algorithms?"


def test_a_very_long_question_is_bounded(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(False))
    result = pipeline.answer_question("patent " * 400)
    assert len(result["question"]) <= pipeline.MAX_QUESTION_CHARS + 2


def test_control_characters_are_stripped(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(False))
    result = pipeline.answer_question("can I\tpatent\x00 software\n")
    assert "\x00" not in result["question"] and "\t" not in result["question"]


def test_a_refusal_says_which_act_is_missing(monkeypatch):
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(False))
    result = pipeline.answer_question("how long does copyright last in India")
    assert result["mode"] == "no_answer"
    assert "Copyright Act" in result["answer"]


def test_feedback_writes_atomically(tmp_path, monkeypatch):
    import csv
    from src import logger

    log = tmp_path / "queries.csv"
    monkeypatch.setattr(logger, "QUERY_LOG", log)
    row = {field: "" for field in logger.FIELDS}
    row["query_id"] = "q1"
    with log.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=logger.FIELDS)
        writer.writeheader()
        writer.writerow(row)

    assert logger.set_feedback("q1", "up") is True
    assert not (tmp_path / "queries.csv.tmp").exists()   # temp file swapped, not left behind
    with log.open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle))[0]["feedback"] == "up"


def test_the_result_reports_whether_the_evidence_was_strong(monkeypatch):
    """eval/results.csv publishes this column, so the pipeline has to provide it."""
    _no_log(monkeypatch)
    monkeypatch.setattr(pipeline.agent, "collect_evidence", _stub_evidence(True))
    monkeypatch.setattr(pipeline.generator, "llm_available", lambda: False)
    result = pipeline.answer_question("can I patent software")
    assert "strong" in result and isinstance(result["strong"], bool)


def test_every_result_has_the_same_keys_including_the_error_path():
    """The UI reads trace, passages and timings on every result, so they must always exist."""
    from src.pipeline import answer_question

    for question in ("", "   ", "\n\n"):
        result = answer_question(question)
        assert result["mode"] == "error"
        for key in ("trace", "trace_text", "passages", "timings", "search_question", "strong"):
            assert key in result, f"{key} missing from the error result"
