"""Tests for the agentic retrieval loop.

These run with no API key, no model and no network: the retriever is replaced
with a stub that returns scripted scores, which is exactly what you want to test
the decision logic against.
"""

import src.agent as agent
from src import config


def test_key_terms_drops_stopwords_and_keeps_content():
    terms = agent.key_terms("What is not patentable in India?")
    assert "patentable" in terms
    assert "what" not in terms and "is" not in terms and "the" not in terms


def test_key_terms_is_deduplicated_and_capped():
    terms = agent.key_terms("patent patent patent novelty novelty inventive step", limit=3)
    assert len(terms) <= 3
    assert len(set(terms)) == len(terms)


def test_plan_starts_with_the_original_question():
    plan = agent.plan_queries("what is not patentable", use_llm=False)
    assert plan[0]["query"] == "what is not patentable"
    assert plan[0]["source"] == "original"


def test_plan_adds_a_key_term_variant_without_an_api():
    plan = agent.plan_queries("can I patent software", use_llm=False)
    assert len(plan) >= 2
    assert any(item["source"] == "key terms" for item in plan)


def test_a_definition_question_plans_a_definition_search():
    plan = agent.plan_queries("What is a trade mark?", use_llm=False)
    assert any(item["source"] == "definition" for item in plan)
    assert any('"trade mark" means' in item["query"] for item in plan)


def test_the_definition_search_uses_the_singular():
    assert agent.definition_query("what are collective marks") == '"collective mark" means'


def test_the_definition_search_replaces_key_terms():
    """Both would do the same job; keeping both pushes the model rewrite out of the budget."""
    plan = agent.plan_queries("What is passing off?", use_llm=False)
    sources = [item["source"] for item in plan]
    assert "definition" in sources
    assert "key terms" not in sources


def test_a_normal_question_has_no_definition_search():
    assert agent.definition_query("can I patent software") == ""


def test_plan_respects_the_attempt_budget():
    plan = agent.plan_queries("what is not patentable", use_llm=False)
    assert len(plan) <= config.MAX_ATTEMPTS


def test_plan_deduplicates_identical_phrasings():
    plan = agent.plan_queries("patentable", use_llm=False)
    queries = [item["query"].lower() for item in plan]
    assert len(queries) == len(set(queries))


def _stub_retriever(scores):
    """Each call to search() returns the next scripted top score."""
    calls = {"n": 0}

    def search(question, top_k=5):
        score = scores[min(calls["n"], len(scores) - 1)]
        calls["n"] += 1
        return [{"chunk_id": "x", "text": "t", "source": "a.pdf", "page": 9,
                 "distance": 1 - score, "score": score}]

    return search, calls


def test_agent_stops_at_the_first_accepted_attempt(monkeypatch):
    search, calls = _stub_retriever([0.80, 0.10])
    monkeypatch.setattr(agent.retriever, "search", search)
    out = agent.collect_evidence("what is not patentable", use_llm=False)
    assert out["accepted"] is True
    assert len(out["trace"]) == 1          # stopped immediately, no wasted attempt
    assert calls["n"] == 1


def test_agent_retries_when_the_first_attempt_is_weak(monkeypatch):
    search, calls = _stub_retriever([0.10, 0.75])
    monkeypatch.setattr(agent.retriever, "search", search)
    out = agent.collect_evidence("what is not patentable", use_llm=False)
    assert out["accepted"] is True
    assert len(out["trace"]) == 2          # first rejected, second accepted
    assert out["trace"][0]["accepted"] is False


def test_agent_gives_up_and_reports_no_evidence(monkeypatch):
    search, _ = _stub_retriever([0.10, 0.05, 0.01])
    monkeypatch.setattr(agent.retriever, "search", search)
    out = agent.collect_evidence("what is the trademark fee for a small enterprise", use_llm=False)
    assert out["accepted"] is False
    assert out["hits"]                      # keeps the closest attempt for inspection
    assert out["hits"][0]["score"] == 0.10  # the best of the rejected attempts


def test_trace_is_human_readable():
    trace = [{"step": 1, "query": "what is not patentable", "source": "original",
              "top_score": 0.672, "top_page": 9, "level": 2, "accepted": True}]
    text = agent.describe_trace(trace)
    assert "original" in text and "0.672" in text and "strong" in text


def test_a_provisional_hit_does_not_end_the_search(monkeypatch):
    """The real failure: 0.659 (distance 0.341) passed the threshold and stopped the loop."""
    monkeypatch.setattr(config, "MAX_DISTANCE", 0.35)
    monkeypatch.setattr(config, "STRONG_DISTANCE", 0.28)
    search, calls = _stub_retriever([0.659, 0.80])
    monkeypatch.setattr(agent.retriever, "search", search)
    out = agent.collect_evidence("can I patent software", use_llm=False)
    assert len(out["trace"]) == 2            # kept searching past the borderline hit
    assert out["trace"][0]["level"] == 1
    assert out["trace"][1]["level"] == 2
    assert calls["n"] == 2


def test_a_provisional_hit_is_still_usable_when_nothing_better_arrives(monkeypatch):
    monkeypatch.setattr(config, "MAX_DISTANCE", 0.35)
    monkeypatch.setattr(config, "STRONG_DISTANCE", 0.28)
    search, _ = _stub_retriever([0.659, 0.10, 0.05])
    monkeypatch.setattr(agent.retriever, "search", search)
    out = agent.collect_evidence("can I patent software", use_llm=False)
    assert out["accepted"] is True
    assert out["strong"] is False
    assert out["hits"][0]["score"] == 0.659


def test_verbatim_statutory_phrase_is_strong_evidence(monkeypatch):
    def search(question, top_k=5):
        return [{"chunk_id": "k", "text": "(k) a computer programme per se or algorithms",
                 "source": "a.pdf", "page": 10, "distance": 0.60, "score": 0.40,
                 "matched_by": "keyword"}]

    monkeypatch.setattr(agent.retriever, "search", search)
    out = agent.collect_evidence("can I patent software", use_llm=False)
    assert out["accepted"] is True and out["strong"] is True
    assert len(out["trace"]) == 1


def test_glossary_maps_software_to_statutory_language():
    terms = agent.statutory_terms("can I patent software")
    assert any("computer programme" in term for term in terms)


def test_glossary_maps_brand_to_trade_mark():
    terms = agent.statutory_terms("can I register my brand name")
    assert "trade mark" in terms


def test_plan_tries_statutory_wording_before_key_terms():
    plan = agent.plan_queries("can I patent software", use_llm=False)
    sources = [item["source"] for item in plan]
    assert sources[0] == "original"
    assert "statutory terms" in sources
    assert sources.index("statutory terms") < sources.index("key terms")


def test_plan_without_glossary_terms_still_works():
    plan = agent.plan_queries("zzzz qqqq", use_llm=False)
    assert plan[0]["source"] == "original"
    assert all(item["query"] for item in plan)


def test_a_matching_rewrite_is_accepted_and_stops_the_loop(monkeypatch):
    """The real case: 'how long does a patent last' -> rewrite 'TERM OF PATENT' -> page 30."""
    monkeypatch.setattr(config, "MAX_DISTANCE", 0.35)
    monkeypatch.setattr(config, "STRONG_DISTANCE", 0.28)

    def search(question, top_k=5):
        if "term of patent" in question.lower():
            return [{"chunk_id": "good", "text": "The term of patent shall be twenty years",
                     "source": "p.pdf", "page": 30, "distance": 0.667, "score": 0.333,
                     "matched_by": "keyword+phrase"}]
        return [{"chunk_id": "bad", "text": "renew the registration of the trade mark",
                 "source": "t.pdf", "page": 13, "distance": 0.421, "score": 0.579,
                 "matched_by": "keyword+vector"}]

    monkeypatch.setattr(agent.retriever, "search", search)
    monkeypatch.setattr(agent, "llm_rewrites", lambda question, max_variants=2: ["TERM OF PATENT"])
    out = agent.collect_evidence("How long does a patent last?", use_llm=True)
    assert out["accepted"] is True
    assert out["hits"][0]["page"] == 30
    assert any(step["level"] == 2 for step in out["trace"])


def test_glossary_covers_the_words_users_actually_type():
    cases = {
        "what rights does a patent give me": "exclusive right",
        "can I register a certification mark": "certification trade mark",
        "how is a patent application published": "publication of application",
        "what counts as an invention": "invention means",
        "can I oppose a registration": "opposition",
    }
    for question, expected in cases.items():
        terms = " ".join(agent.statutory_terms(question))
        assert expected in terms, f"{question!r} did not map to {expected!r} (got {terms!r})"


def test_a_followup_inherits_the_topic_of_the_previous_turn():
    history = [{"role": "user", "content": "can I patent software in India"},
               {"role": "assistant", "content": "Section 3(k) excludes a computer programme per se."}]
    resolved = agent.resolve_followup("what about algorithms?", history)
    assert resolved != "what about algorithms?"
    assert "algorithm" in resolved.lower()


def test_a_standalone_question_is_left_alone():
    history = [{"role": "user", "content": "how long does a trade mark last"}]
    question = "what are the grounds for refusal of registration"
    assert agent.resolve_followup(question, history) == question


def test_no_history_means_no_rewrite():
    assert agent.resolve_followup("and what about that", None) == "and what about that"


def test_followup_does_not_duplicate_words_already_present():
    history = [{"role": "user", "content": "can I patent software"}]
    resolved = agent.resolve_followup("what about software", history)
    assert resolved.lower().count("software") == 1


def test_a_short_but_standalone_question_is_not_treated_as_a_followup():
    history = [{"role": "user", "content": "can I patent software in India"}]
    assert agent.is_followup("what is a patent?", history) is False


def test_a_short_question_that_leans_back_is_a_followup():
    history = [{"role": "user", "content": "can I patent software in India"}]
    assert agent.is_followup("what about it?", history) is True
