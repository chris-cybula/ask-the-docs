# Tests: comparing runs with the baseline
# The table has the baselines first and one row per run, each labelled with its experiment and mode; each run is compared
# with the baseline of its own mode; rates show their difference in percentage points; a retrieval-only run leaves the
# answer columns empty; a difference that rounds away shows as equal; and the table is saved as experiments.md.

import json
from pathlib import Path
from typing import Any

import pytest

from evals import compare


def run(label: str, mode: str, **summary: float | None) -> dict[str, Any]:
    return {"mode": mode, "experiment": {"label": label}, "summary": summary}


BASELINE = run(
    "baseline",
    "full",
    hit_rate_at_5=1.0,
    mrr_at_5=0.94,
    hit_rate_at_20=1.0,
    not_covered_refused=1.0,
    correct=0.84,
    cited_expected=0.69,
    cost_usd=0.015,
    median_first_token_ms=669.0,
)


def test_each_run_shows_its_difference_from_the_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(BASELINE), encoding="utf-8")
    vector = tmp_path / "vector.json"
    vector.write_text(
        json.dumps(
            run(
                "vector-only",
                "full",
                hit_rate_at_5=0.911,
                mrr_at_5=0.80,
                hit_rate_at_20=1.0,
                not_covered_refused=0.6,
            )
        ),
        encoding="utf-8",
    )

    text = compare.compare([vector], [baseline])

    lines = text.splitlines()
    assert lines[5].startswith("| baseline (full) | 100% | 0.94 | 100% | 100% | 84% | 69% |")
    assert lines[6] == (
        "| vector-only (full) | 91% (-9) | 0.80 (-0.14) | 100% (=) | 60% (-40) | – | – | – | – |"
    )
    assert (tmp_path / "experiments.md").read_text(encoding="utf-8") == text


def test_a_difference_that_rounds_away_shows_as_equal() -> None:
    assert compare.change(0.9383, 0.9420, "number") == " (=)"
    assert compare.change(0.912, 0.908, "percent") == " (=)"
    assert compare.change(0.96, 0.94, "number") == " (+0.02)"


def test_a_retrieval_run_is_compared_with_the_retrieval_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)
    full = tmp_path / "baseline.json"
    full.write_text(json.dumps(BASELINE), encoding="utf-8")
    retrieval = tmp_path / "baseline-retrieval.json"
    retrieval.write_text(
        json.dumps(run("baseline", "retrieval", mrr_at_5=0.94, not_covered_refused=0.6)),
        encoding="utf-8",
    )
    lite = tmp_path / "lite.json"
    lite.write_text(
        json.dumps(run("voyage-4-lite", "retrieval", mrr_at_5=0.94, not_covered_refused=0.6)),
        encoding="utf-8",
    )

    lines = compare.compare([lite], [full, retrieval]).splitlines()

    assert lines[6].startswith("| baseline (retrieval) |")
    assert lines[7] == "| voyage-4-lite (retrieval) | – | 0.94 (=) | – | 60% (=) | – | – | – | – |"
