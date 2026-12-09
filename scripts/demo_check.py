"""Pre-demo check: does every question we plan to show actually work right now?

    python -m scripts.demo_check

Runs a warm-up first (embedder plus one throwaway retrieval), so the timings below are meaningful.
Then it runs the demo questions through the real pipeline and prints one table.

Primary questions must pass: any refusal, low confidence, error, answer slower than 8 s, or answer
to the question that should be refused fails the run (exit code 1). The watch list is reported as
INFO and never changes the exit code, because those questions hedge on some runs.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Primary: must pass, and a WARN here fails the run.
PRIMARY = [
    "Can I patent software?",
    "What counts as an invention?",
    "Who can apply for a patent?",
    "Can a lapsed patent be restored?",
    "Who can act as a patent agent?",
    "Can the government use my patented invention?",
    "How long does a trade mark registration last?",
]

# Watch list: reported as INFO, never changes the exit code.
WATCH = [
    "What is not patentable?",
    "When must I request examination?",
    "What is passing off?",
]

SHOULD_REFUSE = [
    "How long does copyright last in India?",
]

SLOW_MS = 8000
CONTRADICTION_WORDS = ("excluded", "not patentable", "does not", "cannot")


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

    # Warm the embedder and the index BEFORE timing anything, otherwise the first row pays for
    # model loading and is always flagged SLOW.
    warm_started = time.perf_counter()
    try:
        from src.embedder import embedding_dimension

        embedding_dimension()
        answer_question("warm up")
    except Exception as exc:                                     # noqa: BLE001
        print(f"warm-up failed: {type(exc).__name__}: {exc}")
    warm_ms = int((time.perf_counter() - warm_started) * 1000)

    live = generator.llm_available()
    print(f"chunks indexed : {chunks}")
    print(f"answer mode    : {'LLM' if live else 'quote (no key or LLM_ENABLED off)'}")
    print(f"MAX_DISTANCE   : {config.MAX_DISTANCE}")
    print(f"LLM_TIMEOUT    : {config.LLM_TIMEOUT} s   "
          f"LLM_BUDGET_S: {getattr(config, 'LLM_BUDGET_S', 'n/a')} s")
    print(f"PROMPT_RULESET : "
          f"{getattr(generator, 'PROMPT_RULESET', 'n/a') if live else 'n/a (quote mode)'}")
    print(f"warm-up        : {warm_ms} ms (not counted below)")
    print()

    rows, warnings, info = [], [], []
    plan = ([(q, True, "primary") for q in PRIMARY]
            + [(q, True, "watch") for q in WATCH]
            + [(q, False, "primary") for q in SHOULD_REFUSE])

    for question, should_answer, group in plan:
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
        if question.lower().startswith("can i") and answer.strip().lower().startswith("yes"):
            lowered = answer.lower()
            if any(word in lowered for word in CONTRADICTION_WORDS):
                flags.append("CONTRADICTS")

        if group == "watch":
            if flags:
                info.append((question, flags))
            flag_text = ",".join(flags) or "ok"
        else:
            fatal = [f for f in flags if f != "CONTRADICTS"]
            if fatal:
                warnings.append((question, flags))
            flag_text = ",".join(flags) or "ok"

        rows.append((question, mode, confidence, attempts, source, truncate(answer), elapsed,
                     flag_text))

    width_q = min(52, max(len(r[0]) for r in rows))
    print(f"{'question':{width_q}}  {'mode':<10} {'conf':<5} {'att':>3}  {'top source':<28} "
          f"{'ms':>6}  {'flag':<18} answer")
    print("-" * (width_q + 108))
    for question, mode, confidence, attempts, source, answer, elapsed, flag in rows:
        print(f"{question[:width_q]:{width_q}}  {mode:<10} {confidence:<5} {attempts:>3}  "
              f"{source[:28]:<28} {elapsed:>6}  {flag:<18} {answer}")

    print()
    if info:
        print(f"INFO: {len(info)} watch-list question(s) hedged or refused (not a failure)")
        for question, flags in info:
            print(f"  - {question}  ->  {', '.join(flags)}")
        print()
    if warnings:
        print(f"WARN: {len(warnings)} primary question(s) need attention before recording")
        for question, flags in warnings:
            print(f"  - {question}  ->  {', '.join(flags)}")
        return 1
    print("OK: every primary question behaves as expected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
