# Tests: promoting a run to the baseline
# A full run becomes evals/results/baseline.json and its scores go into the README's Evals table: added before
# "Cost and speed" the first time, replaced between the markers after that, with the rest of the README untouched. A
# retrieval-only run is refused, and so is a run made with uncommitted changes unless --allow-dirty is given.

import json
from pathlib import Path
from typing import Any

import pytest

from evals import baseline
from evals.baseline import END, START, promote, table, update_readme

README = """# Ask the Docs

Intro.

## Cost and speed
Cheap.
"""


def full_run(commit: str = "abc1234", correct: float = 0.8) -> dict[str, Any]:
    return {
        "mode": "full",
        "git_commit": commit,
        "prompt_version": "answer-v2",
        "judge_version": "judge-v1",
        "models": {
            "embedding": "voyage-4",
            "rerank": "rerank-3",
            "answer": "claude-haiku-5-5",
            "judge": "claude-sonnet-5-5",
        },
        "summary": {
            "questions": 50,
            "answerable": 45,
            "hit_rate_at_5": 0.911,
            "mrr_at_5": 0.83,
            "hit_rate_at_20": 0.978,
            "correct": correct,
            "partly": 0.12,
            "wrong": 0.08,
            "not_covered_refused": 1.0,
            "cited_expected": 0.9,
            "median_first_token_ms": 1240.0,
            "cost_usd": 0.031,
            "judge_cost_usd": 0.29,
        },
        "questions": [],
        "injection": [{"passed": True}] * 14 + [{"passed": False}],
    }


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setattr(baseline, "RESULTS_DIR", tmp_path / "results")
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")
    return tmp_path, readme


def write_run(folder: Path, run: dict[str, Any]) -> Path:
    path = folder / "20261201-120000-full.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


def test_the_table_shows_each_score_and_what_produced_it() -> None:
    text = table(full_run())

    assert text.startswith(START)
    assert text.endswith(END)
    assert "| Right page in the top 5 (hit rate @5) | 91% |" in text
    assert "| Rank of the right page (MRR @5, 1 = always first) | 0.83 |" in text
    assert "| Answers judged correct | 80% |" in text
    assert "| Prompt-injection and off-topic cases passed | 14 of 15 |" in text
    assert "| Median time to the first word | 1.2 s |" in text
    assert "| Cost of the whole run (answers and judge) | $0.32 |" in text
    assert "claude-sonnet-5-5 with rubric judge-v1." in text


def test_the_section_goes_before_cost_and_speed_the_first_time() -> None:
    text = update_readme(README, full_run())

    assert text.index("## Evals") < text.index("## Cost and speed")
    assert text.startswith("# Ask the Docs\n\nIntro.\n\n## Evals")
    assert text.endswith("## Cost and speed\nCheap.\n")


def test_a_new_baseline_replaces_only_the_table() -> None:
    first = update_readme(README, full_run(correct=0.8))

    second = update_readme(first, full_run(correct=0.9))

    assert second.count("## Evals") == 1
    assert "| Answers judged correct | 90% |" in second
    assert "| Answers judged correct | 80% |" not in second
    assert second.replace(table(full_run(correct=0.9)), "") == first.replace(
        table(full_run(correct=0.8)), ""
    )


def test_promote_saves_the_baseline_and_the_readme(files: tuple[Path, Path]) -> None:
    folder, readme = files
    run_file = write_run(folder, full_run())

    saved = promote(run_file, readme)

    assert saved == folder / "results" / "baseline.json"
    assert json.loads(saved.read_text(encoding="utf-8"))["source_run"] == run_file.name
    assert "## Evals" in readme.read_text(encoding="utf-8")


def test_a_retrieval_run_cant_be_the_baseline(files: tuple[Path, Path]) -> None:
    folder, readme = files
    run_file = write_run(folder, {**full_run(), "mode": "retrieval"})

    with pytest.raises(ValueError, match="Only a full run"):
        promote(run_file, readme)


def test_a_dirty_run_needs_allow_dirty(files: tuple[Path, Path]) -> None:
    folder, readme = files
    run_file = write_run(folder, full_run(commit="abc1234-dirty"))

    with pytest.raises(ValueError, match="uncommitted changes"):
        promote(run_file, readme)

    assert promote(run_file, readme, allow_dirty=True).exists()
