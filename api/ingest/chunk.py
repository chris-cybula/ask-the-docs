# Docs chunker
# Splits the parsed sections into search-sized chunks (at most 400 tokens, counted as characters ÷ 4) and writes chunks.json.
# Whole paragraphs and code blocks are packed together, a 50-token overlap links neighbours of the same section, pieces under 50 tokens
# join a neighbour on the same page, and every chunk starts with "Page › Heading". Oversized sections are also split at their bold
# subheadings and collapsible titles. Each chunk keeps its section link, an id that is the same on every run and a hash of its text.
# For eval experiments, --max-tokens picks another chunk size and --output another file name, so the app's chunks.json stays.

import argparse
import hashlib
import math
import re
import statistics
import sys
import textwrap
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from ingest.download import DOCS_DIR
from ingest.parse import (
    FENCE,
    PARSED_FILE,
    SUMMARY_MARK,
    ParsedDocs,
    ParsedPage,
    Section,
    split_fences,
)

CHUNKS_FILE = "chunks.json"

CHARS_PER_TOKEN = 4

HEADER_SEPARATOR = " › "

PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")

SUBHEADING = re.compile(r"\*\*([^*\n]+)\*\*\\?")

MIN_BODY_CHARS = 100

Block = tuple[bool, str]


class ChunkError(Exception):
    pass


class ChunkSettings(BaseModel):
    max_tokens: int = Field(default=400, gt=0)

    overlap_tokens: int = Field(default=50, ge=0)

    min_tokens: int = Field(default=50, ge=0)


class Chunk(BaseModel):
    id: str

    url: str

    title: str

    trail: list[str]

    text: str

    tokens: int

    hash: str


class ChunkedDocs(BaseModel):
    repo: str

    commit: str

    folder: str

    site_url: str

    settings: ChunkSettings

    chunks: list[Chunk]


@dataclass
class Piece:
    url: str

    trail: list[str]

    body: str


def count_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def header(trail: list[str]) -> str:
    return HEADER_SEPARATOR.join(trail)


def full_text(piece: Piece) -> str:
    return f"{header(piece.trail)}\n\n{piece.body}"


def join_blocks(blocks: list[Block]) -> str:
    return "\n\n".join(text for _, text in blocks)


def section_blocks(text: str) -> list[Block]:
    blocks: list[Block] = []
    for is_code, block in split_fences(text):
        if is_code:
            blocks.append((True, block.strip("\n")))
            continue
        paragraphs = (paragraph.strip() for paragraph in PARAGRAPH_BREAK.split(block))
        blocks.extend((False, paragraph) for paragraph in paragraphs if paragraph)
    return blocks


def subheading(block: Block) -> tuple[str, str] | None:
    is_code, text = block
    first, _, rest = text.partition("\n")
    match = None if is_code else SUBHEADING.fullmatch(first.strip())
    if match is None:
        return None
    return match.group(1).strip(), rest.strip()


def split_subheadings(section: Section, blocks: list[Block]) -> list[tuple[list[str], list[Block]]]:
    parts: list[tuple[list[str], list[Block]]] = [(section.trail, [])]
    group: list[str] = []
    for block in blocks:
        found = subheading(block)
        if found is None:
            parts[-1][1].append(block)
            continue
        title, rest = found
        if title.startswith(SUMMARY_MARK):
            group = [title.removeprefix(SUMMARY_MARK).strip()]
            parts.append(([*section.trail, *group], []))
        else:
            parts.append(([*section.trail, *group, title], []))
        if rest:
            parts[-1][1].append((False, rest))
    return [(trail, part) for trail, part in parts if part]


def cut_line(line: str, limit: int) -> list[str]:
    if len(line) <= limit:
        return [line]
    return textwrap.wrap(line, width=limit, break_on_hyphens=False, replace_whitespace=False)


def pack_lines(lines: list[str], limit: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    for line in lines:
        for part in cut_line(line, limit):
            if current and len("\n".join([*current, part])) > limit:
                pieces.append("\n".join(current))
                current = []
            current.append(part)
    if current:
        pieces.append("\n".join(current))
    return pieces


def split_block(block: Block, limit: int) -> list[Block]:
    is_code, text = block
    if len(text) <= limit:
        return [block]
    lines = text.split("\n")
    if not is_code:
        return [(False, piece) for piece in pack_lines(lines, limit)]
    opening = lines[0]
    closing = lines[-1] if len(lines) > 1 and FENCE.match(lines[-1]) else ""
    inner = lines[1:-1] if closing else lines[1:]
    room = max(limit - len(opening) - len(closing) - 2, MIN_BODY_CHARS)
    return [
        (True, "\n".join(filter(None, [opening, piece, closing])))
        for piece in pack_lines(inner, room)
    ]


def overlap(block: Block, chars: int) -> str:
    is_code, text = block
    if is_code or chars == 0:
        return ""
    if len(text) <= chars:
        return text
    tail = text[-chars:]
    for boundary in ("\n", " "):
        if boundary in tail:
            return tail.split(boundary, 1)[1].strip()
    return ""


def pack(blocks: list[Block], limit: int, overlap_chars: int) -> list[str]:
    bodies: list[str] = []
    current: list[Block] = []
    for block in blocks:
        if current and len(join_blocks([*current, block])) > limit:
            bodies.append(join_blocks(current))
            tail = overlap(current[-1], overlap_chars)
            current = (
                [(False, tail)]
                if tail and len(join_blocks([(False, tail), block])) <= limit
                else []
            )
        current.append(block)
    if current:
        bodies.append(join_blocks(current))
    return bodies


def chunk_section(section: Section, settings: ChunkSettings) -> list[Piece]:
    max_chars = settings.max_tokens * CHARS_PER_TOKEN
    blocks = section_blocks(section.text)
    parts = (
        split_subheadings(section, blocks)
        if count_tokens(section.text) > settings.max_tokens
        else [(section.trail, blocks)]
    )
    pieces: list[Piece] = []
    for trail, part in parts:
        limit = max(max_chars - len(header(trail)) - 2, MIN_BODY_CHARS)
        fitted = [piece for block in part for piece in split_block(block, limit)]
        bodies = pack(fitted, limit, settings.overlap_tokens * CHARS_PER_TOKEN)
        pieces.extend(Piece(url=section.url, trail=trail, body=body) for body in bodies)
    return pieces


def merge(first: Piece, second: Piece) -> Piece:
    joint = "\n\n" if first.trail == second.trail else f"\n\n{header(second.trail)}\n\n"
    return Piece(url=first.url, trail=first.trail, body=f"{first.body}{joint}{second.body}")


def join_tiny(pieces: list[Piece], settings: ChunkSettings) -> list[Piece]:
    joined: list[Piece] = []
    for piece in pieces:
        if (
            joined
            and settings.min_tokens
            and min(count_tokens(full_text(joined[-1])), count_tokens(full_text(piece)))
            < settings.min_tokens
        ):
            merged = merge(joined[-1], piece)
            if count_tokens(full_text(merged)) <= settings.max_tokens:
                joined[-1] = merged
                continue
        joined.append(piece)
    return joined


def chunk_page(page: ParsedPage, settings: ChunkSettings) -> list[Chunk]:
    pieces = [piece for section in page.sections for piece in chunk_section(section, settings)]
    numbers: Counter[str] = Counter()
    chunks: list[Chunk] = []
    for piece in join_tiny(pieces, settings):
        anchor = piece.url.partition("#")[2]
        key = f"{page.path}#{anchor}" if anchor else page.path
        numbers[key] += 1
        text = full_text(piece)
        chunks.append(
            Chunk(
                id=f"{key}:{numbers[key]}",
                url=piece.url,
                title=page.title,
                trail=piece.trail,
                text=text,
                tokens=count_tokens(text),
                hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        )
    return chunks


def chunk_docs(docs: ParsedDocs, settings: ChunkSettings | None = None) -> ChunkedDocs:
    settings = settings or ChunkSettings()
    return ChunkedDocs(
        repo=docs.repo,
        commit=docs.commit,
        folder=docs.folder,
        site_url=docs.site_url,
        settings=settings,
        chunks=[chunk for page in docs.pages for chunk in chunk_page(page, settings)],
    )


def load_parsed(docs_dir: Path) -> ParsedDocs:
    parsed_file = docs_dir / PARSED_FILE
    if not parsed_file.is_file():
        raise ChunkError(f"No {PARSED_FILE} in {docs_dir}. Run: python -m ingest.parse")
    try:
        return ParsedDocs.model_validate_json(parsed_file.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise ChunkError(
            f"{PARSED_FILE} doesn't match the parser's format. Run: python -m ingest.parse ({error})"
        ) from error


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split the parsed docs into chunks for search.")
    parser.add_argument(
        "--max-tokens", type=int, default=400, help="largest chunk in tokens (default 400)"
    )
    parser.add_argument(
        "--output",
        default=CHUNKS_FILE,
        help=f"file name in the docs folder (default {CHUNKS_FILE})",
    )
    args = parser.parse_args(argv)
    if Path(args.output).name != args.output or not args.output.endswith(".json"):
        print("Chunk stopped: --output must be a .json file name, not a path.", file=sys.stderr)
        return 1

    try:
        docs = load_parsed(DOCS_DIR)
    except ChunkError as error:
        print(f"Chunk stopped: {error}", file=sys.stderr)
        return 1

    chunked = chunk_docs(docs, ChunkSettings(max_tokens=args.max_tokens))
    output = DOCS_DIR / args.output
    output.write_text(chunked.model_dump_json(indent=2), encoding="utf-8")
    sizes = [chunk.tokens for chunk in chunked.chunks] or [0]
    print(
        f"{len(chunked.chunks)} chunks from {len(docs.pages)} pages. Tokens: smallest {min(sizes)}, "
        f"median {int(statistics.median(sizes))}, largest {max(sizes)}, {sum(sizes)} in all."
    )
    print(f"Saved in {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
