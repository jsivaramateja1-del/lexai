"""One command that answers "is this project working right now?"

    python -m scripts.check_all

Runs the unit tests, the system test drive and a quick retrieval probe, then
prints one verdict. Use it before every commit, before every demo, and as the
first thing you run when something feels wrong — it separates "the code broke"
from "the environment broke" in about fifteen seconds.

Exit code is 0 only when everything passes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

RESULTS: list[tuple[str, bool, str]] = []


def run(label: str, args: list[str], timeout: int = 600) -> None:
    print(f"\n── {label} " + "─" * max(0, 58 - len(label)))
    try:
        completed = subprocess.run(
            [PY, *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        RESULTS.append((label, False, "timed out"))
        print("timed out")
        return

    tail = (completed.stdout or completed.stderr).strip().splitlines()[-6:]
    for line in tail:
        print(line)
    RESULTS.append((label, completed.returncode == 0, "" if completed.returncode == 0 else "failed"))


def run_unit_tests() -> None:
    """Unit tests need the dev requirements; skip with a clear message if pytest is absent."""
    print("\n── unit tests " + "─" * 43)
    import importlib.util
    if importlib.util.find_spec("pytest") is None:
        print("   skipped: pytest not installed (pip install -r requirements-dev.txt)")
        RESULTS.append(("unit tests", None, "skipped — dev dependencies not installed"))
        return
    code = subprocess.call([sys.executable, "-m", "pytest", "tests", "-q"])
    RESULTS.append(("unit tests", code == 0, "pytest tests -q"))
    print("   PASS" if code == 0 else "   FAIL")


def probe() -> None:
    """Ask one question the corpus must answer, and one it must refuse."""
    print("\n── retrieval probe " + "─" * 40)
    sys.path.insert(0, str(ROOT))
    try:
        from src import retriever
        from src.pipeline import answer_question
    except Exception as exc:                                       # noqa: BLE001
        RESULTS.append(("retrieval probe", False, f"import failed: {exc}"))
        print(f"import failed: {exc}")
        return

    try:
        chunks = retriever.stats()["chunks"]
    except Exception as exc:                                       # noqa: BLE001
        RESULTS.append(("retrieval probe", False, f"vector store unavailable: {exc}"))
        print(f"vector store unavailable: {exc}")
        return
    if chunks == 0:
        RESULTS.append(("retrieval probe", False, "index is empty — run: python -m scripts.ingest --reset"))
        print("index is empty — run: python -m scripts.ingest --reset")
        return

    answerable = answer_question("can I patent software")
    refused = answer_question("how long does copyright last in India")

    ok_answer = answerable["mode"] != "no_answer"
    pages = [hit["page"] for hit in answerable["passages"]]
    ok_page = 10 in pages
    ok_refusal = refused["mode"] == "no_answer"

    print(f"index: {chunks} chunks")
    print(f"answerable question -> mode {answerable['mode']}, pages {pages[:5]}")
    print(f"off-topic question   -> mode {refused['mode']}")

    detail = []
    if not ok_answer:
        detail.append("answerable question was refused")
    if not ok_page:
        detail.append("page 10 (Section 3(k)) not retrieved")
    if not ok_refusal:
        detail.append("off-topic question was answered")
    RESULTS.append(("retrieval probe", ok_answer and ok_page and ok_refusal, "; ".join(detail)))


def main() -> None:
    run_unit_tests()
    run("system test drive", ["tests/selfdrive.py"])
    probe()

    print("\n" + "=" * 62)
    failed = 0
    for label, ok, detail in RESULTS:
        status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        print(f"{status}  {label}" + (f" — {detail}" if detail else ""))
        failed += 0 if ok is not False else 1
    print("=" * 62)

    if failed:
        print(f"{failed} check(s) failed. Fix the first one before looking at the rest.")
        sys.exit(1)
    print("Everything passes. The project is in a demo-able state.")


if __name__ == "__main__":
    main()
