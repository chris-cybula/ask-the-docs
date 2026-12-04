# Tests: checking citations
# Valid markers are kept and become the list of sources used, which /ask turns into section links; a made-up marker is removed
# from the text and reported; an answer with no markers, or only made-up ones, uses no source; markers inside code
# and markdown links aren't citations; grouped markers like [1, 3] are split.

from app.answer.citations import check_citations, find_markers


def test_valid_markers_become_the_sources_used() -> None:
    citations = check_citations("Use a composer [2]. Register it in Program.cs [1][2].", 5)

    assert citations.used == [1, 2]
    assert citations.removed == []
    assert citations.text == "Use a composer [2]. Register it in Program.cs [1][2]."


def test_a_made_up_marker_is_removed() -> None:
    citations = check_citations("Use a composer [2]. It also needs a restart [6].", 5)

    assert citations.text == "Use a composer [2]. It also needs a restart."
    assert citations.used == [2]
    assert citations.removed == [6]


def test_zero_is_not_a_source() -> None:
    citations = check_citations("Something [0] and more [1].", 5)

    assert citations.text == "Something and more [1]."
    assert citations.removed == [0]


def test_an_answer_with_no_markers_uses_no_source() -> None:
    citations = check_citations("Register the handler in Program.cs.", 5)

    assert citations.used == []


def test_an_answer_with_only_made_up_markers_uses_no_source() -> None:
    citations = check_citations("Register the handler [7].", 5)

    assert citations.used == []
    assert citations.text == "Register the handler."


def test_grouped_markers_are_split() -> None:
    citations = check_citations("Both pages say so [1, 3, 9].", 5)

    assert citations.text == "Both pages say so [1][3]."
    assert citations.used == [1, 3]
    assert citations.removed == [9]


def test_code_is_never_read_as_a_citation() -> None:
    answer = (
        "Read the first argument with `args[1]` [2]:\n\n"
        "```csharp\nvar first = items[0];\nvar second = items[7];\n```\n\n"
        "Then see the [docs](https://docs.umbraco.com) and [1](https://example.com) [3]."
    )

    citations = check_citations(answer, 5)

    assert citations.text == answer
    assert citations.used == [2, 3]
    assert citations.removed == []
    assert [marker.numbers for marker in find_markers(answer)] == [[2], [3]]


def test_an_unclosed_code_block_is_still_code() -> None:
    answer = "Do this [1]:\n\n```csharp\nvar x = items[4];"

    assert check_citations(answer, 2).text == answer
