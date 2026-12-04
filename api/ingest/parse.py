# Docs parser
# Reads the published pages (the ones SUMMARY.md lists, in its order) and keeps each page's title, description and
# docs.umbraco.com URL, and its sections by heading with the heading trail and a link to the section, which chunking,
# search and citations build on.
# GitBook tags, images and HTML become plain Markdown; code is left as it is.

import argparse
import html
import posixpath
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import BaseModel

from ingest.download import DOCS_DIR, DownloadError, Manifest, page_path
from ingest.source import UMBRACO_CMS_17, DocsSource

PARSED_FILE = "parsed.json"

SUMMARY_FILE = "SUMMARY.md"

SUMMARY_LINK = re.compile(r"\]\(([^)\s#]+\.md)\)")

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)

FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})")

HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")

INCLUDE = re.compile(r'\{%-?\s*include\s+"([^"]+)"\s*-?%\}')

CONTENT_REF = re.compile(r"\{%-?\s*content-ref\b.*?%\}.*?\{%-?\s*endcontent-ref\s*-?%\}", re.DOTALL)

TAG = re.compile(r"\\?\{%-?\s*(end)?([a-z-]+)\b(.*?)-?%\\?\}")

ATTRIBUTE = re.compile(r'([A-Za-z-]+)="([^"]*)"')

COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)

FIGURE = re.compile(r"<figure\b.*?</figure>", re.DOTALL | re.IGNORECASE)

IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")

LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")

CODE_TAG = re.compile(r"</?code>", re.IGNORECASE)

SUMMARY_MARK = "▸"

SUMMARY_OPEN = re.compile(r"<summary[^>]*>", re.IGNORECASE)

SUMMARY_CLOSE = re.compile(r"</summary>", re.IGNORECASE)

CELL_END = re.compile(r"</t[dh]>", re.IGNORECASE)

LINE_BREAK = re.compile(r"<br\s*/?>|</p>|</tr>|</li>|</div>|</details>", re.IGNORECASE)

HTML_TAG = re.compile(
    r"</?(?:a|b|strong|em|i|u|kbd|mark|span|p|div|details|table|thead|tbody|tr|td|th"
    r"|ul|ol|li|sup|sub|img|picture|source|figcaption)\b[^>]*>",
    re.IGNORECASE,
)

EMPHASIS = re.compile(r"\*\*|__|(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)")

ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|<>])")

TRAILING_SPACE = re.compile(r"[ \t]+\n")

BLANK_LINES = re.compile(r"\n{3,}")


class ParseError(Exception):
    pass


class Section(BaseModel):
    heading: str

    level: int

    trail: list[str]

    url: str

    text: str


class ParsedPage(BaseModel):
    path: str

    url: str

    title: str

    description: str | None

    hidden: bool

    sections: list[Section]


class ParsedDocs(BaseModel):
    repo: str

    commit: str

    folder: str

    site_url: str

    pages: list[ParsedPage]


def published_pages(summary: str) -> list[str]:
    links = [link for link in SUMMARY_LINK.findall(summary) if "://" not in link]
    return list(dict.fromkeys(posixpath.normpath(link) for link in links))


def page_url(site_url: str, path: str) -> str:
    route = path.removesuffix(".md")
    if route == "README":
        return site_url
    return f"{site_url}/{route.removesuffix('/README')}"


def heading_text(raw: str) -> str:
    text = LINK.sub(r"\1", raw)
    text = HTML_TAG.sub("", CODE_TAG.sub("", text))
    text = EMPHASIS.sub("", text.replace("`", ""))
    text = html.unescape(ESCAPE.sub(r"\1", text))
    return " ".join(text.split())


def slugify(heading: str) -> str:
    slug = re.sub(r"[^\w\s.-]", "", heading.lower())
    slug = re.sub(r"\s", "-", slug.strip())
    return f"id-{slug}" if slug[:1].isdigit() else slug


def split_front_matter(text: str, path: str) -> tuple[dict[str, Any], str]:
    match = FRONT_MATTER.match(text)
    if match is None:
        return {}, text
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError as error:
        raise ParseError(f"{path}: the front matter isn't valid YAML ({error})") from error
    return (meta if isinstance(meta, dict) else {}), text[match.end() :]


def inline_includes(text: str, path: str, read_page: Callable[[str], str]) -> str:

    def include(match: re.Match[str]) -> str:
        target = posixpath.normpath(posixpath.join(posixpath.dirname(path), match.group(1)))
        try:
            included = read_page(target)
        except (OSError, DownloadError) as error:
            raise ParseError(f"{path}: can't include {match.group(1)} ({error})") from error
        return split_front_matter(included.replace("\r\n", "\n"), target)[1]

    return INCLUDE.sub(include, text)


def split_fences(text: str) -> list[tuple[bool, str]]:
    blocks: list[tuple[bool, str]] = []
    lines: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        marker = FENCE.match(line)
        if fence is None and marker:
            blocks.append((False, "\n".join(lines)))
            lines, fence = [line], marker.group(1)
        elif fence is not None and marker and marker.group(1).startswith(fence):
            lines.append(line)
            blocks.append((True, "\n".join(lines)))
            lines, fence = [], None
        else:
            lines.append(line)
    blocks.append((fence is not None, "\n".join(lines)))
    return [block for block in blocks if block[1].strip()]


def render_tag(match: re.Match[str]) -> str:
    if match.group(1):
        return ""
    name = match.group(2)
    attributes = dict(ATTRIBUTE.findall(match.group(3)))
    title = attributes.get("title", "")
    if name in ("code", "tab") and title:
        return f"**{title}**"
    if name == "swagger":
        method = attributes.get("method", "").upper()
        route = attributes.get("baseUrl", "") + attributes.get("path", "")
        summary = attributes.get("summary", "")
        return f"**{method} {route}**" + (f": {summary}" if summary else "")
    if name == "swagger-parameter":
        details = [attributes.get("in", ""), attributes.get("type", "")]
        if attributes.get("required") == "true":
            details.append("required")
        return f"- `{attributes.get('name', '')}` ({', '.join(filter(None, details))}):"
    if name == "swagger-response":
        return f"- Response {attributes.get('status', '')}: {attributes.get('description', '')}"
    return ""


def clean_prose(text: str) -> str:
    text = COMMENT.sub("", text)
    text = CONTENT_REF.sub("", text)
    text = FIGURE.sub("", text)
    text = TAG.sub(render_tag, text)
    text = IMAGE.sub("", text)
    text = LINK.sub(r"\1", text)
    text = CODE_TAG.sub("`", text)
    text = SUMMARY_OPEN.sub(f"\n**{SUMMARY_MARK} ", text)
    text = SUMMARY_CLOSE.sub("**\n", text)
    text = CELL_END.sub(" | ", text)
    text = LINE_BREAK.sub("\n", text)
    text = html.unescape(HTML_TAG.sub("", text))
    return TRAILING_SPACE.sub("\n", text)


class SectionBuilder:
    def __init__(self, title: str, url: str) -> None:
        self.title = title
        self.url = url
        self.sections: list[Section] = []
        self.trail: list[tuple[int, str]] = []
        self.anchors: Counter[str] = Counter()
        self.current = Section(heading=title, level=1, trail=[title], url=url, text="")
        self.lines: list[str] = []

    def start(self, level: int, heading: str) -> None:
        self.finish()
        while self.trail and self.trail[-1][0] >= level:
            self.trail.pop()
        self.trail.append((level, heading))
        trail = [text for _, text in self.trail]
        if self.trail[0][0] != 1:
            trail.insert(0, self.title)
        url = self.url if level == 1 else f"{self.url}#{self.anchor(heading)}"
        self.current = Section(heading=heading, level=level, trail=trail, url=url, text="")

    def anchor(self, heading: str) -> str:
        slug = slugify(heading)
        seen = self.anchors[slug]
        self.anchors[slug] += 1
        return slug if seen == 0 else f"{slug}-{seen}"

    def add(self, text: str) -> None:
        self.lines.append(text)

    def finish(self) -> None:
        text = BLANK_LINES.sub("\n\n", "\n".join(self.lines)).strip()
        if text:
            self.sections.append(self.current.model_copy(update={"text": text}))
        self.lines = []


def find_title(blocks: list[tuple[bool, str]]) -> str | None:
    for is_code, block in blocks:
        if is_code:
            continue
        for line in block.split("\n"):
            match = HEADING.match(line)
            if match and len(match.group(1)) == 1:
                return heading_text(match.group(2))
    return None


def fallback_title(meta: dict[str, Any], path: str) -> str:
    title = meta.get("meta.Title")
    if isinstance(title, str) and title.strip():
        return title.strip()
    name = PurePosixPath(path)
    stem = name.parent.name if name.stem == "README" else name.stem
    return (stem or "Home").replace("-", " ").capitalize()


def clean_description(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return " ".join(value.split()) or None


def split_sections(blocks: list[tuple[bool, str]], title: str, url: str) -> list[Section]:
    builder = SectionBuilder(title, url)
    for is_code, block in blocks:
        if is_code:
            builder.add(block)
            continue
        for line in block.split("\n"):
            match = HEADING.match(line)
            if match:
                builder.start(len(match.group(1)), heading_text(match.group(2)))
            else:
                builder.add(line)
    builder.finish()
    return builder.sections


def parse_page(
    markdown: str, path: str, site_url: str, read_page: Callable[[str], str]
) -> ParsedPage:
    meta, body = split_front_matter(markdown.replace("\r\n", "\n"), path)
    body = inline_includes(body, path, read_page)
    blocks = [
        (is_code, block if is_code else clean_prose(block)) for is_code, block in split_fences(body)
    ]
    title = find_title(blocks) or fallback_title(meta, path)
    url = page_url(site_url, path)
    return ParsedPage(
        path=path,
        url=url,
        title=title,
        description=clean_description(meta.get("description")),
        hidden=meta.get("hidden") is True,
        sections=split_sections(blocks, title, url),
    )


def parse_docs(docs_dir: Path, source: DocsSource) -> ParsedDocs:
    manifest_file = docs_dir / "manifest.json"
    if not manifest_file.is_file():
        raise ParseError(f"No downloaded docs in {docs_dir}. Run: python -m ingest.download")
    manifest = Manifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    if manifest.commit != source.commit or manifest.folder != source.folder:
        raise ParseError(
            f"The downloaded docs are {manifest.folder} at {manifest.commit[:7]}, but the pinned docs are "
            f"{source.folder} at {source.commit[:7]}. Run: python -m ingest.download"
        )

    pages_dir = docs_dir / "pages"

    def read_page(relative: str) -> str:
        return page_path(pages_dir, relative).read_text(encoding="utf-8")

    downloaded = {file.path for file in manifest.files}
    if SUMMARY_FILE not in downloaded:
        raise ParseError(
            f"The downloaded docs have no {SUMMARY_FILE}, so the published pages are unknown."
        )
    published = published_pages(read_page(SUMMARY_FILE))
    missing = [path for path in published if path not in downloaded]
    if missing:
        raise ParseError(
            f"{SUMMARY_FILE} lists pages that weren't downloaded: {', '.join(missing[:5])}"
        )

    pages = [parse_page(read_page(path), path, source.site_url, read_page) for path in published]
    return ParsedDocs(
        repo=source.repo,
        commit=source.commit,
        folder=source.folder,
        site_url=source.site_url,
        pages=pages,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parse the downloaded docs into pages and sections."
    )
    parser.parse_args(argv)

    try:
        docs = parse_docs(DOCS_DIR, UMBRACO_CMS_17)
    except ParseError as error:
        print(f"Parse stopped: {error}", file=sys.stderr)
        return 1

    output = DOCS_DIR / PARSED_FILE
    output.write_text(docs.model_dump_json(indent=2), encoding="utf-8")
    sections = sum(len(page.sections) for page in docs.pages)
    hidden = sum(page.hidden for page in docs.pages)
    print(
        f"{len(docs.pages)} pages ({hidden} hidden), {sections} sections from "
        f"{docs.folder} at {docs.commit[:7]}."
    )
    print(f"Saved in {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
