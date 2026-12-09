"""Exercise the UI flows with Streamlit's own test harness.

    python tests/apptest_flows.py

What this checks: the interface - buttons, queueing, busy state, clearing, persistence, and the
error path. Retrieval quality is measured by scripts/run_eval.py and scripts/faithfulness.py.

The pipeline is stubbed on purpose: this file answers "does the UI behave", and a stub lets it
force a refusal and an exception on demand, which a real corpus cannot do deterministically.

    LEXAI_REAL_PIPELINE=1 python tests/apptest_flows.py

runs the same flows against the real pipeline. The two checks that inject an exception are then
reported as SKIP, because a real pipeline cannot be asked to fail on command.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.embedder as embedder                                  # noqa: E402
import src.pipeline as pipeline                                  # noqa: E402
import src.retriever as retriever                                # noqa: E402

REAL = os.getenv("LEXAI_REAL_PIPELINE") == "1"

CALLS: list[str] = []
BUSY_WHEN_CALLED: list[bool] = []


def stub_answer(question: str, history=None):
    """A result shaped like the real one, with a refusal and an error path."""
    import streamlit as st

    CALLS.append(question)
    BUSY_WHEN_CALLED.append(bool(st.session_state.get("busy")))

    if "copyright" in question.lower():
        return {"query_id": "refusal-1", "question": question, "strong": False,
                "confidence": "none", "answer": "The provided documents do not cover this. "
                "I can only answer from the ingested IP documents.",
                "mode": "no_answer", "error": "", "sources": [], "passages": [],
                "retrieval_ms": 3, "llm_ms": 0, "total_ms": 3, "timings": {}, "trace": [],
                "trace_text": "", "evidence_query": "", "search_question": question,
                "disclaimer": ""}
    if "explode" in question.lower():
        raise RuntimeError("simulated pipeline failure")
    if "fail twice" in question.lower():
        raise RuntimeError("simulated failure, second attempt")
    return {"query_id": f"q-{len(CALLS)}", "question": question, "strong": True,
            "confidence": "high", "answer": f"Answer about: {question}",
            "mode": "extractive", "error": "",
            "sources": [{"source": "Patents_Act_1970.pdf", "page": 10, "score": 0.764}],
            "passages": [{"chunk_id": "c1", "source": "Patents_Act_1970.pdf", "page": 10,
                          "text": "computer programme per se", "score": 0.764,
                          "distance": 0.236, "matched_by": "keyword"}],
            "retrieval_ms": 12, "llm_ms": 0, "total_ms": 12, "timings": {},
            "trace": [{"step": 1, "query": question, "source": "original", "top_score": 0.7,
                       "top_page": 10, "matched_by": "vector", "level": 2, "accepted": True}],
            "trace_text": "", "evidence_query": "", "search_question": question,
            "disclaimer": ""}


if REAL:
    PIPELINE = "real (embedder + ChromaDB retriever + answer pipeline as shipped)"
else:
    PIPELINE = "stubbed (no embedder, no retriever, no API)"
    retriever.stats = lambda: {"chunks": 628, "collection": "ip_documents"}
    embedder.embedding_dimension = lambda: 384
    pipeline.answer_question = stub_answer

from streamlit.testing.v1 import AppTest                        # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []
SKIPPED: list[tuple[str, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))


def skip(name: str, why: str) -> None:
    """A check that needs the stub. Reported, never counted as a pass."""
    SKIPPED.append((name, why))


def error_boxes(at: AppTest) -> list[str]:
    """Every st.error on the page, main area and sidebar. A red box must never appear."""
    return [e.value for e in at.error] + [e.value for e in at.sidebar.error]


def app() -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    return at


def button(at: AppTest, label: str):
    return next((b for b in at.button if b.label == label), None)


def answers(at: AppTest) -> list[str]:
    return [m["content"] for m in at.session_state["messages"] if m["role"] == "assistant"]


def ask_via_box(at: AppTest, question: str) -> None:
    at.chat_input[0].set_value(question).run()


# --------------------------------------------------------------- the seven original flows
def run_flow_round(round_number: int) -> None:
    at = app()
    record(f"r{round_number} 1 initial render", not at.exception and not error_boxes(at),
           f"exceptions={str(at.exception)[:40]} errors={error_boxes(at)}")

    button(at, "Can I patent software?").click().run()
    record(f"r{round_number} 2 example A answers", len(answers(at)) == 1,
           f"{len(answers(at))} answers")

    button(at, "What is not patentable?").click().run()
    history = answers(at)
    record(f"r{round_number} 3 example B answers, A kept", len(history) == 2,
           f"{len(history)} answers")

    button(at, "What counts as an invention?").click().run()
    record(f"r{round_number} 4 example C answers", len(answers(at)) == 3,
           f"{len(answers(at))} answers")

    button(at, "Clear conversation").click().run()
    record(f"r{round_number} 5 clear empties the conversation",
           at.session_state["messages"] == [] and not at.exception,
           f"{len(at.session_state['messages'])} messages, {len(at.exception)} exceptions")

    button(at, "What rights does a patent give me?").click().run()
    record(f"r{round_number} 6 example after clear answers", len(answers(at)) == 1,
           f"{len(answers(at))} answers")

    ask_via_box(at, "what is a collective mark")
    record(f"r{round_number} 7 chat input answers", len(answers(at)) == 2,
           f"{len(answers(at))} answers")

    ask_via_box(at, "how long does copyright last in india")
    last = at.session_state["messages"][-1]["content"] if at.session_state["messages"] else ""
    record(f"r{round_number} 8 refusal renders text", "do not cover" in last, last[:44])

    if REAL:
        skip(f"r{round_number} 9 pipeline error is visible", "needs an injected exception")
    else:
        ask_via_box(at, "please explode")
        last = at.session_state["messages"][-1]["content"] if at.session_state["messages"] else ""
        record(f"r{round_number} 9 pipeline error is visible", "went wrong" in last, last[:44])

    record(f"r{round_number} 10 no exceptions or error boxes at the end",
           not at.exception and not error_boxes(at),
           f"exceptions={str(at.exception)[:40]} errors={error_boxes(at)}")


# ------------------------------------------------------------ the four cases from the review
def run_new_cases(round_number: int) -> None:
    at = app()

    # A. the same question fails twice: two visible errors, unique ids, no DuplicateWidgetID
    if REAL:
        skip(f"r{round_number} 11 same failure twice", "needs an injected exception")
    else:
        ask_via_box(at, "fail twice")
        ask_via_box(at, "fail twice")
        errors = [m for m in at.session_state["messages"]
                  if m["role"] == "assistant" and m.get("error")]
        ids = [m.get("id") for m in at.session_state["messages"]]
        record(f"r{round_number} 11 same failure twice",
               len(errors) == 2 and not at.exception and len(set(ids)) == len(ids),
               f"{len(errors)} errors, {len(set(ids))} unique ids, {len(at.exception)} exceptions")

    # B. busy is True while the pipeline runs, False afterwards
    at2 = app()
    BUSY_WHEN_CALLED.clear()
    button(at2, "Can I patent software?").click().run()
    if REAL:
        # BUSY_WHEN_CALLED is filled by the stub only; the real pipeline cannot be observed
        # from inside. The invariant itself is still covered by check 13.
        skip(f"r{round_number} 12 busy true during processing", "needs the stub to observe busy")
    else:
        record(f"r{round_number} 12 busy true during processing",
               bool(BUSY_WHEN_CALLED) and all(BUSY_WHEN_CALLED),
               f"observed {BUSY_WHEN_CALLED}")
    record(f"r{round_number} 13 busy false afterwards",
           at2.session_state["busy"] is False, f"busy={at2.session_state['busy']}")

    # C. the question appears exactly once in the transcript
    at3 = app()
    ask_via_box(at3, "what is a collective mark")
    asked = [m for m in at3.session_state["messages"] if m["role"] == "user"]
    record(f"r{round_number} 14 question appears once", len(asked) == 1,
           f"{len(asked)} user message(s)")

    # D. clear immediately after an answer, then click an example
    at4 = app()
    button(at4, "Can I patent software?").click().run()
    button(at4, "Clear conversation").click().run()
    button(at4, "What is not patentable?").click().run()
    record(f"r{round_number} 15 clear then example works",
           len(answers(at4)) == 1 and not at4.exception,
           f"{len(answers(at4))} answers, {len(at4.exception)} exceptions")

    # E. input edge cases: empty, whitespace, very long, Hindi, Tamil, emoji
    at5 = app()
    ask_via_box(at5, "")
    ask_via_box(at5, "   ")
    record(f"r{round_number} 16 empty input does nothing",
           at5.session_state["messages"] == [] and not at5.exception,
           f"{len(at5.session_state['messages'])} messages")

    at6 = app()
    ask_via_box(at6, "x" * 1500)
    asked = [m for m in at6.session_state["messages"] if m["role"] == "user"]
    record(f"r{round_number} 17 long input is capped",
           bool(asked) and len(asked[0]["content"]) <= 1000 and not at6.exception,
           f"stored {len(asked[0]['content']) if asked else 0} chars")

    at7 = app()
    for text in ("\u092a\u0947\u091f\u0947\u0902\u091f \u0915\u094d\u092f\u093e \u0939\u0948",
                 "\u0b95\u0bbe\u0baa\u0bcd\u0baa\u0bc1\u0bb0\u0bbf\u0bae\u0bc8 \u0b8e\u0ba9\u0bcd\u0bb1\u0bbe\u0bb2\u0bcd \u0b8e\u0ba9\u0bcd\u0ba9",
                 "patent \U0001f600\u2705"):
        ask_via_box(at7, text)
    record(f"r{round_number} 18 hindi/tamil/emoji do not crash",
           not at7.exception and len(answers(at7)) == 3,
           f"{len(answers(at7))} answers, {len(at7.exception)} exceptions")
    record(f"r{round_number} 19 no error boxes anywhere", not error_boxes(at7), f"{error_boxes(at7)}")


for round_number in (1, 2, 3):
    run_flow_round(round_number)
    run_new_cases(round_number)

print()
print(f"pipeline under test : {PIPELINE}")
print(f"checks              : {len(RESULTS)} run, {len(SKIPPED)} skipped, "
      f"{len(RESULTS) + len(SKIPPED)} total")
print()
width = max(len(name) for name, _, _ in RESULTS)
for name, ok, detail in RESULTS:
    print(f"{'PASS' if ok else 'FAIL'}  {name:{width}}  {detail}")
for name, why in SKIPPED:
    print(f"SKIP  {name:{width}}  {why}")

failed = [name for name, ok, _ in RESULTS if not ok]
print()
print(f"{len(RESULTS) - len(failed)} passed, {len(failed)} failed, {len(SKIPPED)} skipped")
if failed:
    sys.exit(1)
