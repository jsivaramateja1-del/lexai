"""Exercise the UI flows with Streamlit's own test harness.

    python tests/apptest_flows.py

Each flow is run three times, in sequence, against a stubbed pipeline, so the check is about the
interface rather than about retrieval. The stub returns a normal answer, a refusal, or an error
depending on the question, which is what the flows need.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.embedder as embedder                                  # noqa: E402
import src.pipeline as pipeline                                  # noqa: E402
import src.retriever as retriever                                # noqa: E402

retriever.stats = lambda: {"chunks": 628, "collection": "ip_documents"}
embedder.embedding_dimension = lambda: 384

CALLS: list[str] = []


def stub_answer(question: str, history=None):
    """A result shaped like the real one, with a refusal and an error path."""
    CALLS.append(question)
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


pipeline.answer_question = stub_answer

from streamlit.testing.v1 import AppTest                        # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))


def app() -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    return at


def button(at: AppTest, label: str):
    return next((b for b in at.button if b.label == label), None)


def answers(at: AppTest) -> list[str]:
    return [m["content"] for m in at.session_state["messages"] if m["role"] == "assistant"]


def ask_via_box(at: AppTest, question: str) -> None:
    at.chat_input[0].set_value(question).run()


def run_flow_round(round_number: int) -> None:
    at = app()
    record(f"r{round_number} initial render", not at.exception, str(at.exception)[:80])

    # 1. click example A -> an answer appears
    button(at, "Can I patent software?").click().run()
    record(f"r{round_number} 1 example A answers", len(answers(at)) == 1, f"{len(answers(at))} answers")

    # 2. click example B -> a second answer, A still in history
    button(at, "What is not patentable?").click().run()
    history = answers(at)
    record(f"r{round_number} 2 example B answers, A kept", len(history) == 2,
           f"{len(history)} answers: {[h[:24] for h in history]}")

    # 3. click example C -> a third answer
    button(at, "What counts as an invention?").click().run()
    record(f"r{round_number} 3 example C answers", len(answers(at)) == 3, f"{len(answers(at))} answers")

    # 4. clear -> empty conversation, no exception
    button(at, "Clear conversation").click().run()
    record(f"r{round_number} 4 clear empties the conversation",
           at.session_state["messages"] == [] and not at.exception,
           f"{len(at.session_state['messages'])} messages, {len(at.exception)} exceptions")

    # 5. click an example straight after clear -> an answer appears
    button(at, "What rights does a patent give me?").click().run()
    record(f"r{round_number} 5 example after clear answers", len(answers(at)) == 1,
           f"{len(answers(at))} answers")

    # 6. the chat box takes the same path
    ask_via_box(at, "what is a collective mark")
    record(f"r{round_number} 6 chat input answers", len(answers(at)) == 2, f"{len(answers(at))} answers")

    # 7. a refusal renders the refusal text, not a blank screen
    ask_via_box(at, "how long does copyright last in india")
    last = at.session_state["messages"][-1]["content"] if at.session_state["messages"] else ""
    record(f"r{round_number} 7 refusal renders text", "do not cover" in last, last[:48])

    # 8. a pipeline failure shows an error message, not a blank screen
    ask_via_box(at, "please explode")
    last = at.session_state["messages"][-1]["content"] if at.session_state["messages"] else ""
    record(f"r{round_number} 8 error is visible", "went wrong" in last, last[:48])

    record(f"r{round_number} no exceptions at the end", not at.exception, str(at.exception)[:80])


for round_number in (1, 2, 3):
    run_flow_round(round_number)

print()
width = max(len(name) for name, _, _ in RESULTS)
for name, ok, detail in RESULTS:
    print(f"{'PASS' if ok else 'FAIL'}  {name:{width}}  {detail}")

failed = [name for name, ok, _ in RESULTS if not ok]
print()
print(f"{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
if failed:
    sys.exit(1)
