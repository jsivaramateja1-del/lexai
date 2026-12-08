"""Build a self-contained dashboard HTML from the project's own logs.

    python -m scripts.build_dashboard_html

Writes analytics/dashboard.html — one file, no dependencies, no Power BI. Open it in a browser
and print to PDF for the report. Charts are inline SVG, so the file works offline and can be
emailed as-is.

This exists because a dashboard is a deliverable, not a tool: if Power BI is unavailable, the
figures still have to exist. The numbers here come from the same CSVs Power BI would read.
"""

from __future__ import annotations

import csv
import html
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUERY_DATA = ROOT / "analytics" / "dashboard_data.csv"
QUERY_LOG = ROOT / "analytics" / "queries.csv"
EVAL_RESULTS = ROOT / "eval" / "results.csv"
OUT = ROOT / "analytics" / "dashboard.html"


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row]


def band(ms: float) -> str:
    if ms < 300:
        return "<300 ms"
    if ms < 1000:
        return "300–1000 ms"
    if ms < 3000:
        return "1–3 s"
    return ">3 s"


def bars(title: str, pairs: list[tuple[str, float]], unit: str = "") -> str:
    """A horizontal bar chart as inline SVG. No libraries, no network."""
    if not pairs:
        return f"<section><h2>{html.escape(title)}</h2><p class='empty'>no data</p></section>"
    top = max(value for _, value in pairs) or 1
    rows = []
    for label, value in pairs:
        width = max(2.0, (value / top) * 420)
        rows.append(
            f"<div class='bar-row'>"
            f"<span class='bar-label'>{html.escape(str(label))}</span>"
            f"<svg width='430' height='18' role='img' aria-label='{html.escape(str(label))}: {value}'>"
            f"<rect x='0' y='3' width='{width:.1f}' height='12' rx='3' class='bar'/></svg>"
            f"<span class='bar-value'>{value:,.0f}{unit}</span>"
            f"</div>"
        )
    return f"<section><h2>{html.escape(title)}</h2>{''.join(rows)}</section>"


def card(label: str, value: str, note: str = "") -> str:
    return (
        f"<div class='card'><div class='card-value'>{html.escape(value)}</div>"
        f"<div class='card-label'>{html.escape(label)}</div>"
        f"{f'<div class=card-note>{html.escape(note)}</div>' if note else ''}</div>"
    )


def usage_page() -> str:
    rows = read_rows(QUERY_DATA) or read_rows(QUERY_LOG)
    if not rows:
        return ("<section><h2>Usage</h2><p class='empty'>No query log found. Run the app or "
                "<code>python -m scripts.run_eval</code> first.</p></section>")

    total = len(rows)
    modes = Counter(row.get("answer_mode", "") or "unknown" for row in rows)

    def flag(row: dict, name: str) -> int:
        """Read a flag column, or derive it from answer_mode when the log is the raw one."""
        if row.get(name) not in (None, ""):
            return int(row[name])
        mode = (row.get("answer_mode") or "").strip()
        if name == "refused":
            return int(mode == "no_answer")
        return int(bool(mode) and mode not in ("no_answer", "error"))

    answered = sum(flag(row, "answered") for row in rows)
    refused = sum(flag(row, "refused") for row in rows)
    latencies = []
    for row in rows:
        try:
            latencies.append(float(row.get("total_ms") or 0))
        except ValueError:
            continue
    latency_bands = Counter(band(value) for value in latencies)

    sources = Counter()
    for row in rows:
        combined = (row.get("sources") or "").strip()
        if combined:
            for part in combined.split("|"):
                part = part.strip()
                if " p." in part:
                    sources[part] += 1
            continue
        document = (row.get("source_doc") or "").strip()
        page = (row.get("top_page") or "").strip()
        if document and page:
            sources[f"{document} p.{page}"] += 1

    attempts = Counter()
    for row in rows:
        try:
            attempts[int(row.get("attempts") or 0) or 1] += 1
            continue
        except (TypeError, ValueError):
            pass
        trace = row.get("agent_trace") or ""
        attempts[trace.count("->") or 1] += 1

    feedback = Counter(row.get("feedback") or "none" for row in rows)

    cards = "".join([
        card("questions logged", f"{total:,}", "development and testing traffic"),
        card("answered", f"{answered:,}", f"{100 * answered / total:.0f}% of questions"),
        card("refused", f"{refused:,}", f"{100 * refused / total:.1f}% refusal rate"),
        card("median latency", f"{statistics.median(latencies):.0f} ms" if latencies else "—",
             "retrieval plus model, end to end"),
    ])

    body = [
        f"<div class='cards'>{cards}</div>",
        bars("How questions were answered", modes.most_common()),
        bars("Passages cited most often", sources.most_common(8)),
        bars("End-to-end latency", sorted(latency_bands.items())),
        bars("Search phrasings per question", sorted(attempts.items())),
        bars("Feedback recorded", feedback.most_common()),
    ]
    return "".join(body)


def eval_page() -> str:
    rows = read_rows(EVAL_RESULTS)
    if not rows:
        return ("<section><h2>Evaluation</h2><p class='empty'>No evaluation results. Run "
                "<code>python -m scripts.run_eval</code>.</p></section>")

    answerable = [r for r in rows if str(r.get("answerable")).lower() == "true"]
    unanswerable = [r for r in rows if str(r.get("answerable")).lower() != "true"]
    hit = sum(int(r.get("retrieval_hit") or 0) for r in answerable)
    top1 = sum(int(r.get("top1_correct") or 0) for r in answerable)
    answered = sum(1 for r in answerable if str(r.get("refused")) == "0")
    refused_ok = sum(1 for r in unanswerable if str(r.get("refused")) == "1")
    cited = sum(int(r.get("cited") or 0) for r in answerable if str(r.get("refused")) == "0")

    def pct(a: int, b: int) -> str:
        return f"{100 * a / b:.1f}%" if b else "—"

    cards = "".join([
        card("retrieval hit@5", pct(hit, len(answerable)), f"{hit} of {len(answerable)} answerable"),
        card("top-1 correct", pct(top1, len(answerable)), "several questions have three valid pages"),
        card("answered", f"{answered}/{len(answerable)}", "the rest were refused by the guard"),
        card("off-topic refused", f"{refused_ok}/{len(unanswerable)}", "refusal is a threshold, not a proof"),
        card("citations present", pct(cited, max(1, answered)), "of answered questions"),
    ])

    table_rows = []
    for row in rows:
        ok = str(row.get("retrieval_hit")) == "1"
        cls = "good" if ok else ("bad" if str(row.get("answerable")).lower() == "true" else "neutral")
        table_rows.append(
            f"<tr class='{cls}'><td>{html.escape(str(row.get('id','')))}</td>"
            f"<td>{html.escape(str(row.get('question',''))[:78])}</td>"
            f"<td>{html.escape(str(row.get('expected_pages','')))}</td>"
            f"<td>{html.escape(str(row.get('retrieved_pages',''))[:26])}</td>"
            f"<td>{'yes' if ok else 'no'}</td>"
            f"<td>{'refused' if str(row.get('refused')) == '1' else 'answered'}</td></tr>"
        )

    table = (
        "<section><h2>Per-question results</h2>"
        "<p class='note'>Rows in red are answerable questions where retrieval missed. "
        "Nothing is averaged away.</p>"
        "<table><thead><tr><th>id</th><th>question</th><th>expected</th><th>retrieved</th>"
        "<th>hit</th><th>outcome</th></tr></thead><tbody>"
        + "".join(table_rows)
        + "</tbody></table></section>"
    )
    return f"<div class='cards'>{cards}</div>" + table


CSS = """
:root{--ink:#1b1f24;--muted:#5a6470;--line:#d8d2c4;--accent:#8a5a12;--good:#1f7a4d;--bad:#b4432f;--tint:#f7f3ea;}
*{box-sizing:border-box}
body{margin:0;padding:28px 34px 60px;font:14px/1.55 Inter,'Segoe UI',system-ui,sans-serif;color:var(--ink);background:#fff;max-width:1080px}
h1{font-size:24px;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 22px;font-size:13px}
h2{font-size:15px;margin:26px 0 10px;padding-bottom:5px;border-bottom:1px solid var(--line)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:14px 0 6px}
.card{border:1px solid var(--line);border-radius:10px;padding:12px 14px;background:var(--tint)}
.card-value{font-size:22px;font-weight:700;letter-spacing:-.02em}
.card-label{font-size:12px;color:var(--muted)}
.card-note{font-size:11px;color:var(--muted);margin-top:3px}
.bar-row{display:flex;align-items:center;gap:10px;margin:3px 0}
.bar-label{width:210px;font-size:12px;color:var(--muted);text-align:right;flex:none}
.bar{fill:var(--accent);opacity:.85}
.bar-value{font-size:12px;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:12px}
th{text-align:left;padding:6px;border-bottom:1px solid var(--line);color:var(--muted);font-weight:600}
td{padding:5px 6px;border-bottom:1px solid #eee;vertical-align:top}
tr.good td{background:#f2faf6}
tr.bad td{background:#fdf1ee}
tr.neutral td{background:#fafafa}
.empty,.note{color:var(--muted);font-size:12px}
.foot{margin-top:30px;padding-top:10px;border-top:1px solid var(--line);color:var(--muted);font-size:11px}
@media print{body{padding:0;max-width:none}h2{break-after:avoid}.card{break-inside:avoid}}
"""


def main() -> None:
    stamp = datetime.now().strftime("%d %B %Y, %H:%M")
    document = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LexAI — dashboard</title><style>{CSS}</style></head>
<body>
<h1>LexAI — usage and quality dashboard</h1>
<p class="sub">Generated {stamp} from the project's own query log and evaluation results.
Print this page to PDF for the report.</p>

<h2 style="border:0;margin-top:8px">Page 1 · How the system was used</h2>
{usage_page()}

<h2 style="border:0;margin-top:34px">Page 2 · How well it works</h2>
{eval_page()}

<p class="foot">LexAI · CDS208 final project, problem statement #4 · J. V. Audi Siva Rama Teja, PRN 250200278.
General information extracted from public documents, not legal advice.</p>
</body></html>"""

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(document, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")
    print("open it in a browser, then print to PDF for the report")


if __name__ == "__main__":
    main()
