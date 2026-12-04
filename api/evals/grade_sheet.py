# Grading sheet: python -m evals.grade_sheet evals/runs/<run>.json
# Picks 15 judged answers from a full eval run (the same 15 every time for that run) and writes <run>-grade.html next to it:
# a page where you grade each answer yourself as correct, partly or wrong without seeing the judge's verdict. Once all 15
# are graded it reveals the judge's verdicts, counts how many agree (the target is at least 13 of 15) and lists the
# disagreements with the judge's reasons, ready to copy. Where you disagree, fix the judge's rubric, never the questions.
# The questions are spread across types, so the sample covers how-to, exact-name, concept, two-page and not-covered cases.

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

TEMPLATE = Path(__file__).resolve().parent / "grade_sheet.template"

SAMPLE_SIZE = 15

TARGET_AGREEMENT = 13

JUDGED = {"correct", "partly", "wrong"}


def pick(
    questions: list[dict[str, Any]], seed: str, size: int = SAMPLE_SIZE
) -> list[dict[str, Any]]:
    judged = [question for question in questions if question.get("verdict") in JUDGED]
    by_type: dict[str, list[dict[str, Any]]] = {}
    for question in judged:
        by_type.setdefault(question["type"], []).append(question)
    shuffler = random.Random(seed)
    for group in by_type.values():
        shuffler.shuffle(group)
    sample: list[dict[str, Any]] = []
    while len(sample) < size and any(by_type.values()):
        for group in by_type.values():
            if group and len(sample) < size:
                sample.append(group.pop())
    return sorted(sample, key=lambda question: question["id"])


def sheet_rows(sample: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": question["id"],
            "type": question["type"],
            "question": question["question"],
            "expected": question.get("expected", ""),
            "answer": question.get("answer") or "(no answer)",
            "judge": question["verdict"],
            "reason": question.get("judge_reason") or "",
        }
        for question in sample
    ]


def build(run_file: Path) -> Path:
    run = json.loads(run_file.read_text(encoding="utf-8"))
    sample = pick(run["questions"], run.get("started_at", run_file.stem))
    if not sample:
        raise ValueError("This run has no judged answers. Grade a full run: --mode full --yes.")
    data = {
        "run": run_file.stem,
        "target": TARGET_AGREEMENT,
        "judgeVersion": run.get("judge_version", ""),
        "rows": sheet_rows(sample),
    }
    literal = json.dumps(data, ensure_ascii=False, indent=2).replace("</", "<\\/")
    output = run_file.with_name(f"{run_file.stem}-grade.html")
    output.write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("__SHEET__", literal),
        encoding="utf-8",
        newline="\n",
    )
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m evals.grade_sheet",
        description="Write a blind grading page for 15 judged answers from a full eval run.",
    )
    parser.add_argument(
        "run_file", type=Path, help="a full run, e.g. evals/runs/20261201-120000-full.json"
    )
    args = parser.parse_args(argv)
    try:
        output = build(args.run_file)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Couldn't build the grading sheet: {error}")
    print(f"Wrote {output}. Open it in a browser and grade all {SAMPLE_SIZE} before comparing.")


if __name__ == "__main__":
    main()
