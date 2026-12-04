# Tests: docs chunker
# Short sections stay whole, long ones split under the maximum with an overlap, code blocks stay whole unless too big on their own,
# tiny pieces join a neighbour, oversized sections split at bold subheadings, every chunk starts with its header, ids are unique
# and stable, and the command writes chunks.json.

import itertools
import json
from pathlib import Path

import pytest

from ingest import chunk
from ingest.chunk import ChunkSettings, chunk_docs, chunk_page
from ingest.parse import ParsedDocs, ParsedPage, Section

SITE = "https://docs.umbraco.com/umbraco-cms/17.latest"

URL = f"{SITE}/install"

SETTINGS = ChunkSettings()


def section(text: str, heading: str = "Requirements", anchor: str = "requirements") -> Section:
    return Section(
        heading=heading,
        level=2,
        trail=["Install Umbraco", heading],
        url=f"{URL}#{anchor}",
        text=text,
    )


def page(*sections: Section) -> ParsedPage:
    return ParsedPage(
        path="install.md",
        url=URL,
        title="Install Umbraco",
        description=None,
        hidden=False,
        sections=list(sections),
    )


def paragraphs(count: int) -> str:
    return "\n\n".join(
        f"Paragraph {number} explains one more step of the install in plain words, "
        f"with enough detail to be useful on its own when somebody searches for it."
        for number in range(count)
    )


def code_block(lines: int) -> str:
    body = "\n".join(
        f'var setting{number} = config["Umbraco:CMS:Setting{number}"];' for number in range(lines)
    )
    return f"```csharp\n{body}\n```"


def test_a_short_section_gives_one_chunk() -> None:
    chunks = chunk_page(page(section(paragraphs(3))), SETTINGS)

    assert len(chunks) == 1
    assert chunks[0].url == f"{URL}#requirements"
    assert chunks[0].trail == ["Install Umbraco", "Requirements"]
    assert chunks[0].tokens == len(chunks[0].text) // 4 + (len(chunks[0].text) % 4 > 0)


def test_a_long_section_gives_several_chunks_under_the_maximum() -> None:
    chunks = chunk_page(page(section(paragraphs(40))), SETTINGS)

    assert len(chunks) > 3
    assert all(item.tokens <= SETTINGS.max_tokens for item in chunks)
    assert all(len(item.text) <= SETTINGS.max_tokens * 4 for item in chunks)


def test_neighbouring_chunks_share_the_overlap() -> None:
    chunks = chunk_page(page(section(paragraphs(40))), SETTINGS)

    for first, second in itertools.pairwise(chunks):
        body = second.text.split("\n\n", 2)[1]
        assert body in first.text
        assert 0 < len(body) <= SETTINGS.overlap_tokens * 4


def test_the_overlap_is_whole_words() -> None:
    long_paragraph = " ".join(f"word{number}" for number in range(600))
    chunks = chunk_page(page(section(long_paragraph)), SETTINGS)
    words = set(long_paragraph.split())

    assert len(chunks) > 1
    assert all(word in words for item in chunks for word in item.text.split("\n\n", 1)[1].split())


def test_a_code_block_is_never_cut() -> None:
    code = code_block(12)
    chunks = chunk_page(page(section(f"{paragraphs(12)}\n\n{code}\n\n{paragraphs(4)}")), SETTINGS)

    assert sum(code in item.text for item in chunks) == 1


def test_a_code_block_bigger_than_the_maximum_is_split_by_lines_and_keeps_its_fences() -> None:
    code = code_block(80)
    chunks = chunk_page(page(section(code)), SETTINGS)
    lines = [line for line in code.split("\n") if not line.startswith("```")]

    assert len(chunks) > 1
    assert all(item.tokens <= SETTINGS.max_tokens for item in chunks)
    for item in chunks:
        body = item.text.split("\n\n", 1)[1]
        assert body.startswith("```csharp\n")
        assert body.endswith("\n```")
    assert [
        line for item in chunks for line in item.text.split("\n") if line.startswith("var ")
    ] == lines


def test_every_chunk_starts_with_the_header() -> None:
    chunks = chunk_page(
        page(section(paragraphs(40)), section("Done.", "Next steps", "next-steps")), SETTINGS
    )

    assert all(item.text.startswith(" › ".join(item.trail) + "\n\n") for item in chunks)


def test_a_tiny_section_joins_its_neighbour_on_the_same_page() -> None:
    chunks = chunk_page(
        page(
            section(paragraphs(3)),
            section("* MediaService", "Related Services", "related-services"),
        ),
        SETTINGS,
    )

    assert len(chunks) == 1
    assert chunks[0].url == f"{URL}#requirements"
    assert "Install Umbraco › Related Services\n\n* MediaService" in chunks[0].text


def test_a_tiny_first_section_joins_the_next_one() -> None:
    chunks = chunk_page(
        page(section("Read this first.", "Intro", "intro"), section(paragraphs(3))), SETTINGS
    )

    assert len(chunks) == 1
    assert chunks[0].text.startswith(
        "Install Umbraco › Intro\n\nRead this first.\n\nInstall Umbraco › Requirements"
    )


def test_an_oversized_section_splits_at_bold_subheadings() -> None:
    text = (
        f"**▸ Umbraco 17**\n\n**System dates are UTC**\n\n{paragraphs(8)}\n\n"
        f"**Models builder moved**\n\n{paragraphs(8)}\n\n**▸ Umbraco 16**\n\n**TinyMCE removed**\n\n{paragraphs(8)}"
    )
    chunks = chunk_page(page(section(text, "Breaking changes", "breaking-changes")), SETTINGS)
    trails = [item.trail[2:] for item in chunks]

    assert ["Umbraco 17", "System dates are UTC"] in trails
    assert ["Umbraco 17", "Models builder moved"] in trails
    assert ["Umbraco 16", "TinyMCE removed"] in trails
    assert all(len(trail) == 2 for trail in trails)


def test_bold_lines_stay_as_text_in_a_section_that_fits() -> None:
    chunks = chunk_page(page(section("**Windows**\n\nRun the installer.")), SETTINGS)

    assert chunks[0].trail == ["Install Umbraco", "Requirements"]
    assert "**Windows**" in chunks[0].text


def test_ids_are_unique_and_the_same_on_every_run() -> None:
    docs_page = page(section(paragraphs(40)), section(paragraphs(3), "Next steps", "next-steps"))
    first = chunk_page(docs_page, SETTINGS)
    second = chunk_page(docs_page, SETTINGS)

    assert [item.id for item in first] == [item.id for item in second]
    assert [item.hash for item in first] == [item.hash for item in second]
    assert len({item.id for item in first}) == len(first)
    assert first[0].id == "install.md#requirements:1"
    assert first[-1].id == "install.md#next-steps:1"


def test_the_command_writes_chunks_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docs = ParsedDocs(
        repo="umbraco/UmbracoDocs",
        commit="abc1234def",
        folder="17/umbraco-cms",
        site_url=SITE,
        pages=[page(section(paragraphs(40)))],
    )
    (tmp_path / "parsed.json").write_text(docs.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(chunk, "DOCS_DIR", tmp_path)

    assert chunk.main([]) == 0

    saved = json.loads((tmp_path / "chunks.json").read_text(encoding="utf-8"))
    assert saved["commit"] == "abc1234def"
    assert saved["settings"] == {"max_tokens": 400, "overlap_tokens": 50, "min_tokens": 50}
    assert len(saved["chunks"]) == len(chunk_docs(docs).chunks)


def test_the_command_stops_without_parsed_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(chunk, "DOCS_DIR", tmp_path)

    assert chunk.main([]) == 1
    assert "python -m ingest.parse" in capsys.readouterr().err
