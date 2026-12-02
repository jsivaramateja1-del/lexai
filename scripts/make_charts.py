"""Generate the dashboard's charts as PNGs, straight from the project's own data.

    python -m scripts.make_charts

Writes analytics/charts/*.png, sized for a report page or a slide. This exists so the
figures in your report come from real logs rather than from a screenshot of Power BI —
and so the numbers can be regenerated the moment the logs change.

If the query log is empty or missing, the script says so and produces the evaluation
charts only, rather than inventing data.
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUERY_LOG = ROOT / "analytics" / "queries.csv"
EVAL_RESULTS = ROOT / "eval" / "results.csv"
OUT = ROOT / "analytics" / "charts"

INK = "#1B1F24"
MUTED = "#5A6470"
ACCENT = "#8A5A12"
ACCENT_SOFT = "#E0B252"
RULE = "#D8D2C4"


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 200,
        "font.size": 10,
        "axes.edgecolor": RULE,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    return plt


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row]


def charts_from_queries(plt) -> list[Path]:
    rows = _rows(QUERY_LOG)
    if not rows:
        print(f"no query log at {QUERY_LOG.relative_to(ROOT)} — skipping usage charts")
        return []

    made: list[Path] = []

    # 1. answer modes
    modes = Counter(row.get("answer_mode", "") for row in rows)
    labels, values = zip(*modes.most_common())
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(labels, values, color=[ACCENT if l in ("llm", "extractive") else ACCENT_SOFT for l in labels])
    ax.set_title("How questions were answered")
    ax.set_ylabel("questions")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = OUT / "answer_modes.png"
    fig.savefig(path)
    plt.close(fig)
    made.append(path)

    # 2. latency distribution
    latencies = []
    for row in rows:
        try:
            latencies.append(float(row.get("total_ms") or 0))
        except ValueError:
            continue
    if latencies:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.hist(latencies, bins=min(12, max(4, len(latencies) // 3)), color=ACCENT_SOFT, edgecolor="white")
        ax.axvline(statistics.median(latencies), color=ACCENT, linewidth=2,
                   label=f"median {statistics.median(latencies):.0f} ms")
        ax.set_title("End-to-end latency per question")
        ax.set_xlabel("milliseconds")
        ax.set_ylabel("questions")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = OUT / "latency.png"
        fig.savefig(path)
        plt.close(fig)
        made.append(path)

    # 3. most-cited pages
    pages = Counter()
    for row in rows:
        for part in (row.get("sources") or "").split("|"):
            part = part.strip()
            if " p." in part:
                pages[part] += 1
    if pages:
        top = pages.most_common(8)[::-1]
        labels = [p[0].replace(".pdf", "") for p in top]
        values = [p[1] for p in top]
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.barh(labels, values, color=ACCENT_SOFT)
        ax.set_title("Passages cited most often")
        ax.set_xlabel("times cited")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = OUT / "top_sources.png"
        fig.savefig(path)
        plt.close(fig)
        made.append(path)

    # 4. agent attempts
    attempts = []
    for row in rows:
        trace = row.get("agent_trace") or ""
        attempts.append(trace.count("->") or 1)
    fig, ax = plt.subplots(figsize=(6, 3.0))
    counts = Counter(attempts)
    ax.bar([str(k) for k in sorted(counts)], [counts[k] for k in sorted(counts)], color=ACCENT_SOFT)
    ax.set_title("Search phrasings tried per question")
    ax.set_xlabel("attempts")
    ax.set_ylabel("questions")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = OUT / "attempts.png"
    fig.savefig(path)
    plt.close(fig)
    made.append(path)
    return made


def charts_from_eval(plt) -> list[Path]:
    rows = _rows(EVAL_RESULTS)
    if not rows:
        print(f"no evaluation results at {EVAL_RESULTS.relative_to(ROOT)} — run: python -m scripts.run_eval")
        return []

    made: list[Path] = []
    answerable = [r for r in rows if r.get("answerable") == "True"]
    unanswerable = [r for r in rows if r.get("answerable") != "True"]

    hit = sum(int(r.get("retrieval_hit") or 0) for r in answerable)
    top1 = sum(int(r.get("top1_correct") or 0) for r in answerable)
    answered = sum(1 for r in answerable if r.get("refused") == "0")
    refused_ok = sum(1 for r in unanswerable if r.get("refused") == "1")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    names = ["hit@5", "top-1", "answered", "off-topic\nrefused"]
    values = [
        100 * hit / max(1, len(answerable)),
        100 * top1 / max(1, len(answerable)),
        100 * answered / max(1, len(answerable)),
        100 * refused_ok / max(1, len(unanswerable)),
    ]
    bars = ax.bar(names, values, color=[ACCENT, ACCENT_SOFT, ACCENT_SOFT, ACCENT_SOFT])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.1f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_title("Evaluation on the fixed question set")
    ax.set_ylabel("percent")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = OUT / "eval_summary.png"
    fig.savefig(path)
    plt.close(fig)
    made.append(path)
    return made


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt = _setup()
    made = charts_from_queries(plt) + charts_from_eval(plt)
    if not made:
        sys.exit("Nothing to chart: no query log and no evaluation results. "
                 "Run: python -m scripts.run_eval")
    print(f"wrote {len(made)} chart(s) to {OUT.relative_to(ROOT)}:")
    for path in made:
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
