# Tests: docs parser
# Page URLs and section anchors match docs.umbraco.com, front matter and titles are read, sections follow the headings,
# GitBook tags, images and HTML become plain Markdown while code stays untouched, and the command writes parsed.json.

import json
import re
from pathlib import Path

import pytest

from ingest import parse
from ingest.download import DocsFile, Manifest, git_blob_sha
from ingest.parse import ParseError, heading_text, page_url, parse_docs, parse_page, slugify
from ingest.source import DocsSource

SITE = "https://docs.umbraco.com/umbraco-cms/17.latest"

SOURCE = DocsSource(
    repo="umbraco/UmbracoDocs", commit="abc1234def", folder="17/umbraco-cms", site_url=SITE
)

PAGE = """---
description: >-
  How to install Umbraco
  on Windows.
hidden: true
---

# Install Umbraco

Umbraco runs on [.NET](https://dotnet.microsoft.com) and **SQL Server**.

{% hint style="info" %}
Check the [requirements](requirements.md) first.
{% endhint %}

<figure><img src="../.gitbook/assets/installer.png" alt=""><figcaption><p>The installer</p></figcaption></figure>

![Screenshot](../.gitbook/assets/screen.png)

## Requirements

{% tabs %}
{% tab title="Windows" %}
{% code title="Program.cs" %}
```csharp
# not a heading
var x = "{% hint %}<div>";
```
{% endcode %}
{% endtab %}
{% endtabs %}

### `dotnet` CLI

<details><summary>More</summary>Use <code>dotnet new</code>.</details>

{% content-ref url="requirements.md" %}
[requirements.md](requirements.md)
{% endcontent-ref %}

## Empty heading

## Example

First example.

## Example

Second example.
"""


def no_includes(path: str) -> str:
    raise AssertionError(f"Unexpected include of {path}")


@pytest.mark.parametrize(
    ("path", "url"),
    [
        ("README.md", SITE),
        ("get-started/README.md", f"{SITE}/get-started"),
        ("get-started/installation.md", f"{SITE}/get-started/installation"),
    ],
)
def test_page_urls_follow_the_docs_site(path: str, url: str) -> None:
    assert page_url(SITE, path) == url


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        (
            "Modify the `Cache-Control` header for ImageSharp.Web",
            "modify-the-cache-control-header-for-imagesharp.web",
        ),
        (
            "Add the `Cache-Control` header for rendering using the [ResponseCache attribute](https://learn.microsoft.com/x#y)",
            "add-the-cache-control-header-for-rendering-using-the-responsecache-attribute",
        ),
        ("404 Errors", "id-404-errors"),
        ("1. Create Segments", "id-1.-create-segments"),
        (
            "\\[Recommended]: Configuration via the `appsettings.json` file",
            "recommended-configuration-via-the-appsettings.json-file",
        ),
        (
            "What folders and files should I **exclude** from my source control repository?",
            "what-folders-and-files-should-i-exclude-from-my-source-control-repository",
        ),
        (
            "Example: Hijacking route requests to a 'product' page",
            "example-hijacking-route-requests-to-a-product-page",
        ),
        (
            "Configuring the Cross-Origin Resource Sharing (CORS) middleware",
            "configuring-the-cross-origin-resource-sharing-cors-middleware",
        ),
        ("[IPublishedContent](../../ipublishedcontent/)", "ipublishedcontent"),
    ],
)
def test_section_anchors_match_the_docs_site(heading: str, anchor: str) -> None:
    assert slugify(heading_text(heading)) == anchor


def test_a_page_keeps_title_description_and_url() -> None:
    page = parse_page(PAGE, "get-started/install.md", SITE, no_includes)

    assert page.title == "Install Umbraco"
    assert page.url == f"{SITE}/get-started/install"
    assert page.description == "How to install Umbraco on Windows."
    assert page.hidden is True


def test_sections_follow_the_headings() -> None:
    page = parse_page(PAGE, "get-started/install.md", SITE, no_includes)

    assert [(section.level, section.trail, section.url) for section in page.sections] == [
        (1, ["Install Umbraco"], f"{SITE}/get-started/install"),
        (2, ["Install Umbraco", "Requirements"], f"{SITE}/get-started/install#requirements"),
        (
            3,
            ["Install Umbraco", "Requirements", "dotnet CLI"],
            f"{SITE}/get-started/install#dotnet-cli",
        ),
        (2, ["Install Umbraco", "Example"], f"{SITE}/get-started/install#example"),
        (2, ["Install Umbraco", "Example"], f"{SITE}/get-started/install#example-1"),
    ]


def test_gitbook_markup_becomes_plain_markdown() -> None:
    sections = parse_page(PAGE, "get-started/install.md", SITE, no_includes).sections

    assert sections[0].text == (
        "Umbraco runs on .NET and **SQL Server**.\n\nCheck the requirements first."
    )
    assert sections[2].text == "**▸ More**\nUse `dotnet new`."


def test_code_is_left_as_it_is() -> None:
    requirements = parse_page(PAGE, "get-started/install.md", SITE, no_includes).sections[1]

    assert requirements.text == (
        '**Windows**\n**Program.cs**\n```csharp\n# not a heading\nvar x = "{% hint %}<div>";\n```'
    )


def test_includes_are_inlined() -> None:
    markdown = '# Controllers\n\n{% include "../.gitbook/includes/course.md" %}\n'
    included = {".gitbook/includes/course.md": "---\nicon: book\n---\nTake the MVC course."}

    page = parse_page(markdown, "develop/controllers.md", SITE, included.__getitem__)

    assert page.sections[0].text == "Take the MVC course."


@pytest.mark.parametrize(
    ("markdown", "path", "title", "heading"),
    [
        (
            "---\nmeta.Title: Umbraco Database\n---\n\n## Tables\n\nText.",
            "database.md",
            "Umbraco Database",
            "Tables",
        ),
        ("## Overview\n\nText.", "get-started/README.md", "Get started", "Overview"),
    ],
)
def test_pages_without_a_title_heading_get_one(
    markdown: str, path: str, title: str, heading: str
) -> None:
    page = parse_page(markdown, path, SITE, no_includes)

    assert page.title == title
    assert page.sections[0].trail == [title, heading]


def test_api_reference_blocks_become_readable_text() -> None:
    markdown = (
        "# Media API\n\n"
        '{% swagger method="get" path="/media/item/{id}" baseUrl="/umbraco/delivery/api/v2" summary="Gets a media item" %}\n'
        "{% swagger-description %}\nReturns a single item.\n{% endswagger-description %}\n"
        '{% swagger-parameter in="path" name="id" type="String" required="true" %}\nGUID of the media item\n{% endswagger-parameter %}\n'
        '{% swagger-response status="404: Not Found" description="Media item not found" %}\n{% endswagger-response %}\n'
        "{% endswagger %}\n"
    )

    text = parse_page(markdown, "media.md", SITE, no_includes).sections[0].text

    assert text == (
        "**GET /umbraco/delivery/api/v2/media/item/{id}**: Gets a media item\n\n"
        "Returns a single item.\n\n"
        "- `id` (path, String, required):\nGUID of the media item\n\n"
        "- Response 404: Not Found: Media item not found"
    )


def test_escaped_gitbook_tags_are_removed_too() -> None:
    markdown = '# Page\n\n    \\{% hint style="info" %\\} Refresh the page. \\{% endhint %\\}\n'

    text = parse_page(markdown, "page.md", SITE, no_includes).sections[0].text

    assert text == "Refresh the page."


def test_broken_front_matter_names_the_page() -> None:
    with pytest.raises(ParseError, match=re.escape("broken.md")):
        parse_page("---\ndescription: [unclosed\n---\n# Title\n", "broken.md", SITE, no_includes)


def write_docs(docs_dir: Path, files: dict[str, str], commit: str = SOURCE.commit) -> None:
    pages = docs_dir / "pages"
    entries = []
    for path, text in files.items():
        target = pages / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        content = text.encode()
        entries.append(DocsFile(path=path, sha=git_blob_sha(content), size=len(content)))
    manifest = Manifest(
        repo=SOURCE.repo, commit=commit, folder=SOURCE.folder, licence="MIT", files=entries
    )
    (docs_dir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")


DOCS = {
    "get-started/installation.md": '# Installation\n\n{% include "../.gitbook/includes/course.md" %}\n',
    "README.md": "# Umbraco CMS Documentation\n\nWelcome.\n",
    "get-started/old-installation.md": "# Old installation\n\nNot published any more.\n",
    ".gitbook/includes/course.md": "Take the course.\n",
    "SUMMARY.md": (
        "# Table of contents\n\n* [Home](README.md)\n\n## Get Started\n\n"
        "* [Installation](get-started/installation.md)\n"
        "* [Release notes](https://our.umbraco.com/download/releases/)\n"
        "* [Installation again](get-started/installation.md)\n"
    ),
}


def test_only_published_pages_are_parsed_in_summary_order(tmp_path: Path) -> None:
    write_docs(tmp_path, DOCS)

    docs = parse_docs(tmp_path, SOURCE)

    assert docs.commit == SOURCE.commit
    assert [(page.path, page.url) for page in docs.pages] == [
        ("README.md", SITE),
        ("get-started/installation.md", f"{SITE}/get-started/installation"),
    ]
    assert docs.pages[1].sections[0].text == "Take the course."


def test_a_summary_page_that_wasnt_downloaded_is_refused(tmp_path: Path) -> None:
    docs = {**DOCS, "SUMMARY.md": DOCS["SUMMARY.md"] + "* [Gone](gone.md)\n"}
    write_docs(tmp_path, docs)

    with pytest.raises(ParseError, match=re.escape("weren't downloaded: gone.md")):
        parse_docs(tmp_path, SOURCE)


def test_docs_from_another_commit_are_refused(tmp_path: Path) -> None:
    write_docs(tmp_path, DOCS, commit="0000000old")

    with pytest.raises(ParseError, match=re.escape("Run: python -m ingest.download")):
        parse_docs(tmp_path, SOURCE)


def test_missing_docs_are_explained(tmp_path: Path) -> None:
    with pytest.raises(ParseError, match="No downloaded docs"):
        parse_docs(tmp_path, SOURCE)


def test_the_command_writes_parsed_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_docs(tmp_path, DOCS)
    monkeypatch.setattr(parse, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(parse, "UMBRACO_CMS_17", SOURCE)

    exit_code = parse.main([])

    assert exit_code == 0
    assert "2 pages (0 hidden), 2 sections" in capsys.readouterr().out
    saved = json.loads((tmp_path / "parsed.json").read_text(encoding="utf-8"))
    assert [page["title"] for page in saved["pages"]] == [
        "Umbraco CMS Documentation",
        "Installation",
    ]
