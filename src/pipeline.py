"""The pipeline: question in, grounded answer + citations out.

Read this file top to bottom and you have the whole RAG idea:
    plan queries -> retrieve -> check relevance -> generate -> log

The retrieval step is delegated to src/agent.py, which may try more than one
search phrasing before giving up. Everything else is unchanged.
"""

from __future__ import annotations

import time

from src import agent, generator
from src.config import DISCLAIMER, LLM_BUDGET_S, TOP_K
from src.logger import log_query, new_query_id

MAX_QUESTION_CHARS = 600

# Topics that are named in the problem statement but are not in the corpus. Saying so is more
# useful than a generic refusal: the user learns the limit instead of doubting the system.
OUT_OF_SCOPE = {
    "copyright": "The Copyright Act is not in the knowledge base yet.",
    "design": "The Designs Act is not in the knowledge base yet.",
    "trade secret": "Trade secret protection is not covered by these two Acts.",
    "geographical indication": "The Geographical Indications Act is not in the knowledge base yet.",
}

NO_ANSWER = (
    "The provided documents do not cover this. I can only answer from the "
    "ingested IP documents."
)


def answer_question(
    question: str,
    history: list[dict] | None = None,
    top_k: int = TOP_K,
) -> dict:
    """Run the full RAG loop and return a dict the UI can render directly."""
    # Bound and normalise the input: a very long question costs tokens and gives a prompt a
    # place to hide instructions, and control characters break the HTML the UI renders.
    question = " ".join((question or "").split())
    question = "".join(ch for ch in question if ch.isprintable())
    if len(question) > MAX_QUESTION_CHARS:
        question = question[:MAX_QUESTION_CHARS].rsplit(" ", 1)[0] + " …"
    query_id = new_query_id()
    if not question:
        return _result(query_id, question, "Please type a question.", [], "error", "empty question",
                       confidence="none")

    total_started = time.perf_counter()

    # 1. Retrieve. A follow-up like "what about software?" carries no topic on its own,
    # so retrieval uses a resolved query while the model still answers the original.
    search_question = agent.resolve_followup(question, history)
    retrieve_started = time.perf_counter()
    evidence = agent.collect_evidence(search_question, top_k=top_k)
    hits = evidence["hits"]
    trace = evidence["trace"]
    retrieval_ms = int((time.perf_counter() - retrieve_started) * 1000)

    # 2. Relevance guard: refuse instead of guessing
    best_distance = hits[0]["distance"] if hits else 1.0
    # The agent already decided, using cosine distance AND lexical evidence.
    # Re-testing distance here would silently undo the lexical rule.
    if not evidence["accepted"] or not hits:
        result = _result(
            query_id, question, NO_ANSWER, hits, "no_answer", "",
            retrieval_ms=retrieval_ms, total_ms=_elapsed(total_started),
            strong=bool(evidence.get("strong")),
            confidence="none",
        )
        lowered = question.lower()
        for topic, explanation in OUT_OF_SCOPE.items():
            if topic in lowered:
                result["answer"] = f"{NO_ANSWER} {explanation}"
                break
        result["trace"] = trace
        result["evidence_query"] = ""
        log_query(_log_row(query_id, question, result, best_distance))
        return result

    # 3. Generate (LLM if configured, otherwise verbatim quotes)
    llm_ms = 0
    if generator.llm_available():
        # One budget for the whole question: the corrective second call draws from what is left.
        import time as _time

        deadline = _time.perf_counter() + LLM_BUDGET_S
        messages = generator.build_messages(question, hits, history)
        reply = generator.call_llm(messages, budget_s=deadline - _time.perf_counter())
        llm_ms = int(reply["latency_s"] * 1000)
        text = (reply["text"] or "").strip()
        refused = generator.REFUSAL_MARKER in text.lower()[:120]
        if not reply["error"] and refused and evidence.get("strong"):
            # Strong evidence but a refusal: the model under-read the context.
            # One corrective attempt, because a strong lexical match means the
            # answer is present. Bounded, so this cannot loop.
            nudge_messages = messages + [
                {"role": "user", "content": generator.NUDGE}
            ]
            second = generator.call_llm(nudge_messages,
                                        budget_s=max(0.0, deadline - _time.perf_counter()))
            llm_ms += int(second["latency_s"] * 1000)
            if not second["error"] and second["text"] and \
                    generator.REFUSAL_MARKER not in second["text"].lower()[:120]:
                reply = second

        if not reply["error"] and not (reply.get("text") or "").strip():
            # A 200 response with no usable text is a failure like any other: without this the
            # app showed an empty assistant bubble.
            reply = dict(reply, error="empty reply from the model")

        if reply["error"]:
            # Distinct mode, so the UI and the log can tell "the model was never
            # called" apart from "the model was called and failed".
            answer = generator.extractive_answer(question, hits)
            mode, error = "llm_error", reply["error"]
            answer = (
                f"**Model unavailable — showing source passages instead.**\n\n"
                f"`{reply['error'][:200]}`\n\n{answer}"
            )
        elif generator.REFUSAL_MARKER in (reply["text"] or "").lower()[:120]:
            # The model declined in words. Counting this as an answer inflated the
            # answered rate and depressed the citation rate in the evaluation.
            answer, mode, error = reply["text"], "no_answer", ""
        else:
            answer, mode, error = reply["text"], "llm", ""
    else:
        # Quote mode: no key configured, or LLM_ENABLED is off. Cannot hallucinate.
        answer, mode, error = generator.extractive_answer(question, hits), "extractive", ""

    result = _result(
        query_id, question, answer, hits, mode, error,
        retrieval_ms=retrieval_ms, llm_ms=llm_ms, total_ms=_elapsed(total_started),
        strong=bool(evidence.get("strong")),
        confidence="high" if evidence.get("strong") else "low",
    )
    result["trace"] = trace
    result["trace_text"] = agent.describe_trace(trace)
    result["search_question"] = search_question
    # The phrasing that produced the accepted evidence. The UI centres the source
    # snippet on it, so the cited clause is what the reader sees first.
    winning = next((step for step in trace if step.get("level", 0) >= 2), None)
    result["evidence_query"] = winning["query"] if winning else ""
    log_query(_log_row(query_id, question, result, best_distance))
    return result


def _elapsed(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _result(
    query_id: str,
    question: str,
    answer: str,
    hits: list[dict],
    mode: str,
    error: str,
    retrieval_ms: int = 0,
    llm_ms: int = 0,
    total_ms: int = 0,
    strong: bool = False,
    confidence: str = "high",
) -> dict:
    return {
        "query_id": query_id,
        "question": question,
        "strong": bool(strong),
        # "high" when the evidence was strong, "low" when the answer rests on a provisional
        # match. The UI can use this to show a low-confidence marker instead of presenting a
        # borderline answer as if it were certain.
        "confidence": confidence,
        "answer": answer,
        "mode": mode,
        "error": error,
        "sources": [
            {"source": h["source"], "page": h["page"], "score": h["score"]}
            for h in hits
        ],
        "passages": hits,
        "retrieval_ms": retrieval_ms,
        "llm_ms": llm_ms,
        "total_ms": total_ms,
        "timings": {
            "retrieval_ms": retrieval_ms,
            "llm_ms": llm_ms,
            "total_ms": total_ms,
        },
        # Every result carries these, including the early-exit error result. A caller that
        # reads result["trace"] must not have to know which path produced it.
        "trace": [],
        "trace_text": "",
        "evidence_query": "",
        "search_question": question,
        "disclaimer": DISCLAIMER,
    }


def _log_row(query_id: str, question: str, result: dict, best_distance: float) -> dict:
    return {
        "query_id": query_id,
        "question": question,
        "answer_mode": result["mode"],
        "num_sources": len(result["sources"]),
        "sources": " | ".join(f"{s['source']} p.{s['page']}" for s in result["sources"]),
        "top_distance": round(best_distance, 4),
        "agent_trace": agent.describe_trace(result.get("trace", []))[:400],
        "retrieval_ms": result["retrieval_ms"],
        "llm_ms": result["llm_ms"],
        "total_ms": result["total_ms"],
        "feedback": "",
        "error": result["error"][:300],
    }
