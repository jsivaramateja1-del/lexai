"""Run the evaluation across flag combinations and print one comparison table.

    python -m scripts.measure_flags                  # every combination, dev + both held-out sets
    python -m scripts.measure_flags --combos baseline,heading
    python -m scripts.measure_flags --with-faithfulness

Each combination runs in a subprocess with its own environment, because src.config reads the
flags at import time: changing os.environ inside one process would not reload the modules.

Nothing here changes the code under test. It only sets HEADING_RANKER, CANDIDATE_POOL and
RERANKER, runs the existing evaluation scripts, and parses their summary lines.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SETS = {
    "dev": ROOT / "eval" / "questions.json",
    "heldout": ROOT / "eval" / "heldout.json",
    "heldout2": ROOT / "eval" / "heldout2.json",
}

COMBOS: dict[str, dict[str, str]] = {
    "baseline": {},
    "heading": {"HEADING_RANKER": "true"},
    "pool": {"CANDIDATE_POOL": "30"},
    "reranker": {"RERANKER": "true"},
    "all": {"HEADING_RANKER": "true", "CANDIDATE_POOL": "30", "RERANKER": "true"},
}

METRIC = {
    "hit@5": re.compile(r"retrieval hit@5\s+([\d.]+)%"),
    "top-1": re.compile(r"top-1 correct\s+([\d.]+)%"),
    "refusal": re.compile(r"refusal accuracy\s+([\d.]+)%"),
    "latency": re.compile(r"median latency\s+(\d+)\s*ms"),
}


def run(cmd: list[str], env_extra: dict[str, str], timeout: int = 900) -> str:
    env = dict(os.environ)
    env.update(env_extra)
    env.setdefault("LLM_ENABLED", "false")          # quote mode: free, no key needed
    env.setdefault("PYTHONWARNINGS", "ignore")
    try:
        result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                                timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"ERROR: timed out after {timeout}s"
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()
        return f"ERROR: {tail[-1][:90] if tail else 'failed'}"
    return result.stdout


def parse(output: str) -> dict[str, str]:
    if output.startswith("ERROR:"):
        return {"hit@5": output[:70], "top-1": "", "refusal": "", "latency": ""}
    found = {}
    for name, pattern in METRIC.items():
        match = pattern.search(output)
        found[name] = match.group(1) if match else "—"
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate flag combinations")
    parser.add_argument("--combos", default=",".join(COMBOS),
                        help=f"comma-separated subset of: {', '.join(COMBOS)}")
    parser.add_argument("--sets", default="dev,heldout,heldout2")
    parser.add_argument("--with-faithfulness", action="store_true",
                        help="also run scripts.faithfulness (needs an API key)")
    parser.add_argument("--timeout", type=int, default=900,
                        help="seconds per evaluation run before it is abandoned")
    args = parser.parse_args()

    combos = [name.strip() for name in args.combos.split(",") if name.strip() in COMBOS]
    sets = [name.strip() for name in args.sets.split(",") if name.strip() in SETS]

    print(f"{len(combos) * len(sets)} evaluation run(s) to go. "
          f"Each one reloads the embedding model, so expect ~40-60 s per run.", flush=True)
    rows = []
    for combo in combos:
        flags = COMBOS[combo]
        for name in sets:
            path = SETS[name]
            print(f"  running {combo}/{name} …", flush=True)
            if not path.exists():
                rows.append((combo, name, {"hit@5": "missing", "top-1": "", "refusal": "", "latency": ""}))
                continue
            out = run([sys.executable, "-m", "scripts.run_eval", "--questions", str(path)],
                      flags, timeout=args.timeout)
            rows.append((combo, name, parse(out)))
        if args.with_faithfulness:
            print(f"  running {combo}/faithfulness …", flush=True)
            out = run([sys.executable, "-m", "scripts.faithfulness"], flags,
                      timeout=args.timeout)
            match = re.search(r"mean sentence support\s+([\d.]+)%", out)
            rows.append((combo, "faithfulness", {"hit@5": match.group(1) if match else "—",
                                                 "top-1": "", "refusal": "", "latency": ""}))

    width = max(len(f"{combo}/{name}") for combo, name, _ in rows) + 2
    print(f"{'combo / set':{width}} {'hit@5':>8} {'top-1':>7} {'refusal':>8} {'latency':>9}")
    print("-" * (width + 36))
    for combo, name, values in rows:
        label = f"{combo}/{name}"
        print(f"{label:{width}} {values['hit@5']:>8} {values['top-1']:>7} "
              f"{values['refusal']:>8} {values['latency']:>9}")

    print()
    print("Keep a flag ON by default only if dev improves AND combined held-out does not get worse.")
    print("Combined held-out = heldout + heldout2 (34 answerable questions).")


if __name__ == "__main__":
    main()
