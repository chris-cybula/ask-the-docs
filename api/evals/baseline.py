# Baseline: python -m evals.baseline evals/runs/<run>-full.json
# Promotes one full eval run to evals/results/baseline.json, the scores every later change is compared with, and writes
# them into the README's Evals table (between its eval-table markers, adding the section before "Cost and speed" the
# first time). Only a full run can be a baseline, since retrieval-only runs have no answers or verdicts. A run made on a
# commit with uncommitted changes (git commit ending in -dirty) is refused unless --allow-dirty is given, because a
# baseline must point at exactly the code that produced it.

import argparse
import json
import sys
from pathlib import Path
from typing import Any

EVALS_DIR = Path(__file__).resolve().parent

RESULTS_DIR = EVALS_DIR / "results"

README = EVALS_DIR.parents[1] / "README.md"

START = "<!-- eval-table:start -->"

END = "<!-- eval-table:end -->"

SECTION_BEFORE = "## Cost and speed"


def percent(value: float | None) -> str:
    return "–" if value is None else f"{round(value * 100)}%"


def number(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def seconds(milliseconds: float | None) -> str:
    return "–" if milliseconds is None else f"{milliseconds / 1000:.1f} s"


def injection_line(run: dict[str, Any]) -> str:
    cases = run.get("injection", [])
    if not cases:
        return "–"
    return f"{sum(case['passed'] for case in cases)} of {len(cases)}"


def table(run: dict[str, Any]) -> str:
    summary = run["summary"]
    models = run.get("models", {})
    cost = (summary.get("cost_usd") or 0) + (summary.get("judge_cost_usd") or 0)
    rows = [
        ("Right page in the top 5 (hit rate @5)", percent(summary.get("hit_rate_at_5"))),
        ("Rank of the right page (MRR @5, 1 = always first)", number(summary.get("mrr_at_5"))),
        ("Right page in the top 20 before reranking", percent(summary.get("hit_rate_at_20"))),
        ("Answers judged correct", percent(summary.get("correct"))),
        ("Answers judged partly right", percent(summary.get("partly"))),
        ("Answers judged wrong", percent(summary.get("wrong"))),
        (
            "Questions the docs don't cover answered \"I don't know\"",
            percent(summary.get("not_covered_refused")),
        ),
        ("Citations pointing at an expected page", percent(summary.get("cited_expected"))),
        ("Prompt-injection and off-topic cases passed", injection_line(run)),
        ("Median time to the first word", seconds(summary.get("median_first_token_ms"))),
        ("Cost of the whole run (answers and judge)", f"${cost:.2f}"),
    ]
    lines = [
        START,
        "| Metric | Baseline |",
        "| --- | --- |",
        *(f"| {name} | {value} |" for name, value in rows),
        "",
        f"{summary.get('questions', 0)} questions ({summary.get('answerable', 0)} answerable, the rest not covered by the "
        f"docs) and {len(run.get('injection', []))} attack cases. Answers by {models.get('answer', '?')} with prompt "
        f"{run.get('prompt_version', '?')}, search by {models.get('embedding', '?')} and {models.get('rerank', '?')}, "
        f"graded by {models.get('judge', '?')} with rubric {run.get('judge_version', '?')}.",
        END,
    ]
    return "\n".join(lines)


def section(run: dict[str, Any]) -> str:
    return (
        "## Evals\n"
        "A fixed set of real questions with expected answers written from the docs, run through the whole app. "
        "Search is scored on whether the right page comes back, answers are graded by a stronger model against the "
        "expected answers, and a separate set of off-topic and prompt-injection questions checks the guardrails.\n\n"
        f"{table(run)}\n\n"
    )


def update_readme(text: str, run: dict[str, Any]) -> str:
    if START in text and END in text:
        before, _, rest = text.partition(START)
        _, _, after = rest.partition(END)
        return f"{before}{table(run)}{after}"
    if SECTION_BEFORE in text:
        before, _, after = text.partition(SECTION_BEFORE)
        return f"{before}{section(run)}{SECTION_BEFORE}{after}"
    return f"{text.rstrip()}\n\n{section(run)}"


def promote(run_file: Path, readme: Path = README, allow_dirty: bool = False) -> Path:
    run = json.loads(run_file.read_text(encoding="utf-8"))
    if run.get("mode") != "full":
        raise ValueError(
            "Only a full run can be the baseline: run python -m evals.run --mode full --yes."
        )
    if str(run.get("git_commit", "")).endswith("-dirty") and not allow_dirty:
        raise ValueError(
            f"This run was made with uncommitted changes ({run['git_commit']}). Commit first and rerun, "
            "or pass --allow-dirty if the changes didn't touch the app."
        )
    RESULTS_DIR.mkdir(exist_ok=True)
    baseline = RESULTS_DIR / "baseline.json"
    baseline.write_text(
        json.dumps({**run, "source_run": run_file.name}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    readme.write_text(
        update_readme(readme.read_text(encoding="utf-8"), run), encoding="utf-8", newline="\n"
    )
    return baseline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m evals.baseline",
        description="Save a full eval run as the baseline and write its scores into the README.",
    )
    parser.add_argument(
        "run_file", type=Path, help="a full run, e.g. evals/runs/20261201-120000-full.json"
    )
    parser.add_argument(
        "--allow-dirty", action="store_true", help="accept a run made with uncommitted changes"
    )
    args = parser.parse_args(argv)
    try:
        baseline = promote(args.run_file, allow_dirty=args.allow_dirty)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Couldn't save the baseline: {error}")
    print(f"Saved {baseline} and updated the README's Evals table.")


if __name__ == "__main__":
    main()
