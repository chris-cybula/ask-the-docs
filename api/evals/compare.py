# Compare: python -m evals.compare evals/runs/<run>.json [more runs]
# Lines up eval runs against the baselines, one row per run: what changed, hit rate and MRR
# (Mean Reciprocal Rank) at 5, hit rate at 20, how many not-covered questions got "I don't know", and, for full runs, the
# share judged correct, citations pointing at an expected page, cost and median time to the first word. Each run is
# compared with the baseline of its own mode: evals/results/baseline.json for full runs and baseline-retrieval.json for
# retrieval-only runs, since in a full run Claude also says "I don't know" when the reranker lets a weak match through.
# Each number shows its difference from that baseline, so a change that helps or hurts is easy to spot. The table is
# printed and saved as evals/results/experiments.md. Retrieval-only runs leave the answer columns empty, since they make
# no answers. It only reads saved runs, so it makes no API calls.

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

EVALS_DIR = Path(__file__).resolve().parent

RESULTS_DIR = EVALS_DIR / "results"

BASELINE = RESULTS_DIR / "baseline.json"

RETRIEVAL_BASELINE = RESULTS_DIR / "baseline-retrieval.json"

COLUMNS: list[tuple[str, str, str]] = [
    ("Hit @5", "hit_rate_at_5", "percent"),
    ("MRR @5", "mrr_at_5", "number"),
    ("Hit @20", "hit_rate_at_20", "percent"),
    ("Not covered → I don't know", "not_covered_refused", "percent"),
    ("Correct", "correct", "percent"),
    ("Cited expected", "cited_expected", "percent"),
    ("Cost", "cost_usd", "money"),
    ("First word", "median_first_token_ms", "seconds"),
]


def label(run: dict[str, Any]) -> str:
    experiment = run.get("experiment", {}).get("label", "baseline")
    return f"{experiment} ({run.get('mode', '?')})"


def show(value: float | None, kind: str) -> str:
    if value is None:
        return "–"
    if kind == "percent":
        return f"{round(value * 100)}%"
    if kind == "money":
        return f"${value:.3f}"
    if kind == "seconds":
        return f"{value / 1000:.1f} s"
    return f"{value:.2f}"


def change(value: float | None, base: float | None, kind: str) -> str:
    if value is None or base is None or kind in {"money", "seconds"}:
        return ""
    if kind == "percent":
        points = round(value * 100) - round(base * 100)
        return " (=)" if points == 0 else f" ({points:+d})"
    difference = round(value, 2) - round(base, 2)
    return " (=)" if abs(difference) < 0.005 else f" ({difference:+.2f})"


def row(run: dict[str, Any], baseline: dict[str, Any] | None) -> str:
    summary = run["summary"]
    cells = [label(run)]
    for _name, key, kind in COLUMNS:
        value = summary.get(key)
        base = baseline["summary"].get(key) if baseline else None
        cells.append(show(value, kind) + change(value, base, kind))
    return "| " + " | ".join(cells) + " |"


def table(baselines: list[dict[str, Any]], runs: list[dict[str, Any]]) -> str:
    by_mode = {baseline.get("mode"): baseline for baseline in baselines}
    header = "| Run | " + " | ".join(name for name, _key, _kind in COLUMNS) + " |"
    divider = "| " + " | ".join("---" for _ in range(len(COLUMNS) + 1)) + " |"
    lines = [
        header,
        divider,
        *(row(baseline, None) for baseline in baselines),
        *(row(run, by_mode.get(run.get("mode"))) for run in runs),
    ]
    return "\n".join(lines)


def default_baselines() -> list[Path]:
    return [path for path in (BASELINE, RETRIEVAL_BASELINE) if path.exists()]


def compare(run_files: list[Path], baseline_files: list[Path] | None = None) -> str:
    files = default_baselines() if baseline_files is None else baseline_files
    baselines = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in run_files]
    text = (
        "# Experiments\n"
        "Each run changes one thing against the baseline of its own mode (full or retrieval). Numbers in brackets "
        "are the difference from that baseline, in percentage points for rates.\n\n"
        f"{table(baselines, runs)}\n"
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "experiments.md").write_text(text, encoding="utf-8", newline="\n")
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m evals.compare",
        description="Compare eval runs with the baseline (free, no API calls).",
    )
    parser.add_argument("run_files", type=Path, nargs="+", help="runs from evals/runs/")
    args = parser.parse_args(argv)
    try:
        text = compare(args.run_files)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Couldn't compare the runs: {error}")
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    print(f"Saved {RESULTS_DIR / 'experiments.md'}")


if __name__ == "__main__":
    main()
