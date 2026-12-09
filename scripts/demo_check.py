"""Pre-demo check: does every question we plan to show actually work right now?

    python -m scripts.demo_check

Runs the demo questions through the real pipeline and prints one table. Any question that should
answer but refuses, any low-confidence answer, any error, any answer slower than 8 s, and any
answer to the question that should be refused is flagged WARN.

Exit code is 0 when nothing is flagged, 1 otherwise, so it can gate a recording session.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SHOULD_ANSWER = [
    "Can I patent software?",
    "What is not patentable?",
    "What counts as an invention?",
    "When must I request examination?",
    "Who can apply for a patent?",
    "Can a lapsed patent be restored?",
    "Who can act as a patent agent?",
    "Can the government use my patented invention?",
    "How long does a trade mark registration last?",
    "What is passing off?",
]

SHOULD_REFUSE = [
    "How long does copyright last in India?",
]

SLOW_MS = 8000


def truncate(text: str, width: int = 160) -> str:
    flat = " ".join((text or "").split())
    return flat[:width] + ("…" if len(flat) > width else "")


def main() -> int:
    from src import config, generator
    from src.pipeline import answer_question

    try:
        from src import retriever

        chunks = retriever.stats()["chunks"]
    except Exception as exc:                                     # noqa: BLE001
        print(f"Vector store unavailable: {exc}")
        return 1

    live = generator.llm_available()
    print(f"chunks indexed : {chunks}")
    print(f"answer mode    : {'LLM' if live else 'quote (no key or LLM_ENABLED off)'}")
    print(f"MAX_DISTANCE   : {config.MAX_DISTANCE}")
    print(f"PROMPT_RULESET : {getattr(generator, 'PROMPT_RULESET', 'n/a') if live else 'n/a (quote mode)'}")
    print()

    rows, warnings = [], []
    plan = [(q, True) for q in SHOULD_ANSWER] + [(q, False) for q in SHOULD_REFUSE]

    for question, should_answer in plan:
        started = time.perf_counter()
        try:
            result = answer_question(question)
            error = result.get("error", "")
        except Exception as exc:                                 # noqa: BLE001
            result = {"mode": "error", "answer": "", "confidence": "", "trace": [],
                      "passages": [], "total_ms": 0}
            error = f"{type(exc).__name__}: {exc}"
        elapsed = int((time.perf_counter() - started) * 1000)

        mode = result.get("mode", "")
        confidence = result.get("confidence", "") or "-"
        attempts = len(result.get("trace") or [])
        top = (result.get("passages") or [{}])[0]
        source = f"{top.get('source', '-')} p.{top.get('page', '-')}" if top else "-"
        answer = result.get("answer", "")

        flags = []
        refused = mode == "no_answer"
        if should_answer and refused:
            flags.append("REFUSED")
        if should_answer and not refused and confidence == "low":
            flags.append("LOW-CONF")
        if error or mode in ("error", "llm_error"):
            flags.append("ERROR")
        if elapsed > SLOW_MS:
            flags.append("SLOW")
        if not should_answer and not refused:
            flags.append("ANSWERED-OFF-TOPIC")
        if flags:
            warnings.append((question, flags))

        rows.append((question, mode, confidence, attempts, source, truncate(answer), elapsed,
                     ",".join(flags) or "ok"))

    width_q = min(52, max(len(r[0]) for r in rows))
    print(f"{'question':{width_q}}  {'mode':<10} {'conf':<5} {'att':>3}  {'top source':<28} "
          f"{'ms':>6}  {'flag':<18} answer")
    print("-" * (width_q + 108))
    for question, mode, confidence, attempts, source, answer, elapsed, flag in rows:
        print(f"{question[:width_q]:{width_q}}  {mode:<10} {confidence:<5} {attempts:>3}  "
              f"{source[:28]:<28} {elapsed:>6}  {flag:<18} {answer}")

    print()
    if warnings:
        print(f"WARN: {len(warnings)} question(s) need attention before recording")
        for question, flags in warnings:
            print(f"  - {question}  ->  {', '.join(flags)}")
        return 1
    print("OK: every question behaves as expected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
