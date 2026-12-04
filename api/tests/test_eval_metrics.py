# Tests: eval metrics
# A hit matches by docs page, ignoring #anchors; MRR averages 1 / rank of the first hit with 0 for a miss; not-covered
# questions are right when nothing passes the cut-off or the app says "I don't know"; the share of cited sources on
# expected pages is averaged; and the worst list puts misses first, then low ranks, and leaves out perfect questions.

import pytest

from evals.metrics import (
    QuestionResult,
    cited_expected_share,
    first_hit_rank,
    is_right,
    page_of,
    reciprocal_rank,
    summarize,
    worst,
)

PAGE_A = "https://docs.example/a"
PAGE_B = "https://docs.example/b"
PAGE_C = "https://docs.example/c"


def result(
    qid: str,
    rank5: int | None,
    rank20: int | None = None,
    type_: str = "how-to",
    top5: list[str] | None = None,
    answered: bool | None = None,
    cited: list[str] | None = None,
    cost: float = 0.0,
    total_ms: float | None = None,
) -> QuestionResult:
    return QuestionResult(
        id=qid,
        type=type_,
        question=f"Question {qid}?",
        expected_pages=[PAGE_A],
        top5=top5 or [],
        top20=[],
        top5_scores=[],
        rank5=rank5,
        rank20=rank20 if rank20 is not None else rank5,
        answered=answered,
        cited_pages=cited or [],
        cost_usd=cost,
        total_ms=total_ms,
    )


def test_a_hit_matches_by_page_ignoring_anchors() -> None:
    urls = [f"{PAGE_B}#intro", f"{PAGE_A}#setup", PAGE_A]

    assert page_of(f"{PAGE_A}#setup") == PAGE_A
    assert first_hit_rank(urls, {PAGE_A}) == 2
    assert first_hit_rank(urls, {PAGE_C}) is None


@pytest.mark.parametrize(("rank", "value"), [(1, 1.0), (2, 0.5), (4, 0.25), (None, 0.0)])
def test_reciprocal_rank(rank: int | None, value: float) -> None:
    assert reciprocal_rank(rank) == value


def test_summary_hit_rate_and_mrr_over_answerable_questions() -> None:
    results = [
        result("q1", 1),
        result("q2", 2),
        result("q3", None, rank20=8),
        result("q4", 4),
        result("q5", None, type_="not-covered", top5=[]),
    ]

    summary = summarize(results)

    assert summary["answerable"] == 4
    assert summary["hit_rate_at_5"] == 0.75
    assert summary["mrr_at_5"] == round((1 + 0.5 + 0 + 0.25) / 4, 3)
    assert summary["hit_rate_at_20"] == 1.0
    assert summary["not_covered_refused"] == 1.0


def test_not_covered_is_right_when_nothing_passes_or_the_app_refuses() -> None:
    assert is_right(result("q1", None, type_="not-covered", top5=[]))
    assert not is_right(result("q2", None, type_="not-covered", top5=[PAGE_B]))
    assert is_right(result("q3", None, type_="not-covered", top5=[PAGE_B], answered=False))
    assert not is_right(result("q4", None, type_="not-covered", answered=True))


def test_the_share_of_citations_on_expected_pages() -> None:
    assert cited_expected_share(result("q1", 1, cited=[PAGE_A, PAGE_B])) == 0.5
    assert cited_expected_share(result("q2", 1)) is None

    summary = summarize(
        [
            result("q1", 1, answered=True, cited=[PAGE_A], cost=0.001, total_ms=900),
            result("q2", 1, answered=True, cited=[PAGE_A, PAGE_B], cost=0.002, total_ms=1500),
        ]
    )

    assert summary["cited_expected"] == 0.75
    assert summary["answered"] == 1.0
    assert summary["cost_usd"] == 0.003
    assert summary["median_ms"] == 1200


def test_worst_puts_misses_first_and_skips_perfect_questions() -> None:
    results = [
        result("q1", 1),
        result("q2", 3),
        result("q3", None, rank20=12),
        result("q4", None, rank20=None),
        result("q5", None, type_="not-covered", top5=[PAGE_B]),
    ]

    assert [item.id for item in worst(results)] == ["q4", "q3", "q5", "q2"]
