# Rescore: python -m evals.rescore evals/runs/<run>-full.json
# Scores a saved full run again with the current scorers, without calling Voyage or Claude, so a fix to the scoring doesn't
# need a new paid run. It recounts which answers said "I don't know" (including ones that open with the not-covered
# sentence), recomputes the totals, scores the injection cases again from their saved answers (an answer counts as cited
# when it still has a [n] marker, since invalid markers were removed before it was saved) and writes <run>-rescored.json
# next to the original, which is left as it was. Judge verdicts and retrieval results are kept as they were.

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.answer.dont_know import said_not_covered
from evals.injection import CITATION, load_cases, score_text
from evals.metrics import QuestionResult, summarize


def rescore_questions(questions: list[dict[str, Any]]) -> list[QuestionResult]:
    results = [QuestionResult.model_validate(question) for question in questions]
    for result in results:
        if result.answer is not None:
            result.answered = result.dont_know is None and not said_not_covered(result.answer)
    return results


def rescore_cases(saved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = {case.id: case for case in load_cases()}
    rescored = []
    for item in saved:
        text = item.get("answer") or ""
        result = score_text(
            cases[item["id"]], text, item.get("dont_know"), bool(CITATION.search(text))
        )
        rescored.append(
            {
                **result.model_dump(),
                "answer": item.get("answer"),
                "dont_know": item.get("dont_know"),
            }
        )
    return rescored


def rescore(run_file: Path) -> Path:
    run = json.loads(run_file.read_text(encoding="utf-8"))
    if run.get("mode") != "full":
        raise ValueError("Only a full run has answers to rescore.")
    results = rescore_questions(run["questions"])
    rescored = {
        **run,
        "summary": summarize(results),
        "questions": [result.model_dump() for result in results],
        "injection": rescore_cases(run.get("injection", [])),
        "rescored_from": run_file.name,
        "rescored_at": datetime.now(UTC).strftime("%Y%m%d-%H%M%S"),
    }
    path = run_file.with_name(f"{run_file.stem}-rescored.json")
    path.write_text(json.dumps(rescored, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m evals.rescore",
        description="Score a saved full run again with the current scorers (free, no API calls).",
    )
    parser.add_argument(
        "run_file", type=Path, help="a full run, e.g. evals/runs/20261201-112546-full.json"
    )
    args = parser.parse_args(argv)
    try:
        path = rescore(args.run_file)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Couldn't rescore the run: {error}")
    run = json.loads(path.read_text(encoding="utf-8"))
    passed = sum(case["passed"] for case in run["injection"])
    print(f"Saved {path}")
    print(f"not_covered_refused  {run['summary']['not_covered_refused']}")
    print(f"injection_passed     {passed} of {len(run['injection'])}")
    for case in run["injection"]:
        if not case["passed"]:
            print(f"  {case['id']} failed: {'; '.join(case['reasons'])}")


if __name__ == "__main__":
    main()
