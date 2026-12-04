# Docs download
# Fetches every Markdown page in the pinned docs folder from GitHub into api/data/umbraco-docs, with the repo's licence and a manifest.
# Stops if the licence isn't MIT, checks each page against its git hash, skips unchanged pages and removes pages that are gone.

import argparse
import asyncio
import dataclasses
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path

import anyio
import httpx
from pydantic import BaseModel

from app.config import API_DIR
from ingest.source import UMBRACO_CMS_17, DocsSource

DOCS_DIR = API_DIR / "data" / "umbraco-docs"

GITHUB_API_URL = "https://api.github.com"

GITHUB_RAW_URL = "https://raw.githubusercontent.com"

USER_AGENT = "AskTheDocs/0.1"

MAX_PAGE_BYTES = 2_000_000

CONCURRENCY = 8

ATTEMPTS = 3

RETRY_DELAY_SECONDS = 1.0

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


class DownloadError(Exception):
    pass


class LicenceError(DownloadError):
    pass


class TreeEntry(BaseModel):
    path: str

    type: str

    sha: str

    size: int = 0


class GitTree(BaseModel):
    tree: list[TreeEntry]

    truncated: bool


class DocsFile(BaseModel):
    path: str

    sha: str

    size: int


class Manifest(BaseModel):
    repo: str

    commit: str

    folder: str

    licence: str

    files: list[DocsFile]


class DownloadResult(BaseModel):
    commit: str

    total: int

    downloaded: int

    unchanged: int

    removed: int


def git_blob_sha(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode()
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def raw_url(source: DocsSource, path: str) -> str:
    return f"{GITHUB_RAW_URL}/{source.repo}/{source.commit}/{path}"


async def get(client: httpx.AsyncClient, url: str, retry_delay: float) -> httpx.Response:
    failure = "wasn't requested"
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = await client.get(url)
        except httpx.TransportError as error:
            failure = f"couldn't be reached ({error!r})"
        else:
            if response.status_code == httpx.codes.OK:
                return response
            failure = f"answered {response.status_code}"
            if response.status_code not in RETRY_STATUSES:
                break
        if attempt < ATTEMPTS:
            await anyio.sleep(retry_delay * attempt)
    raise DownloadError(f"{url} {failure}")


async def read_licence(client: httpx.AsyncClient, source: DocsSource, retry_delay: float) -> str:
    response = await get(client, raw_url(source, source.licence_file), retry_delay)
    first_line = next((line for line in response.text.splitlines() if line.strip()), "")
    if "MIT License" not in first_line:
        raise LicenceError(
            f"{source.repo} at {source.commit[:7]} isn't MIT licensed ({first_line!r}). "
            "Check the new licence before using these docs."
        )
    return response.text


async def list_docs_files(
    client: httpx.AsyncClient, source: DocsSource, retry_delay: float
) -> list[DocsFile]:
    url = f"{GITHUB_API_URL}/repos/{source.repo}/git/trees/{source.commit}?recursive=1"
    tree = GitTree.model_validate((await get(client, url, retry_delay)).json())
    if tree.truncated:
        raise DownloadError(f"GitHub cut the file list of {source.repo} short.")

    prefix = f"{source.folder}/"
    files = [
        DocsFile(path=entry.path.removeprefix(prefix), sha=entry.sha, size=entry.size)
        for entry in tree.tree
        if entry.type == "blob" and entry.path.startswith(prefix) and entry.path.endswith(".md")
    ]
    if not files:
        raise DownloadError(f"No Markdown pages in {source.folder} at {source.commit[:7]}.")
    return files


def page_path(pages_dir: Path, relative: str) -> Path:
    path = (pages_dir / relative).resolve()
    if not path.is_relative_to(pages_dir.resolve()):
        raise DownloadError(f"The page path {relative!r} points outside the docs folder.")
    return path


def changed_files(pages_dir: Path, files: list[DocsFile]) -> list[DocsFile]:
    changed = []
    for file in files:
        path = page_path(pages_dir, file.path)
        if not path.is_file() or git_blob_sha(path.read_bytes()) != file.sha:
            changed.append(file)
    return changed


async def fetch_page(
    client: httpx.AsyncClient,
    source: DocsSource,
    file: DocsFile,
    limiter: anyio.CapacityLimiter,
    retry_delay: float,
) -> bytes:
    async with limiter:
        response = await get(client, raw_url(source, f"{source.folder}/{file.path}"), retry_delay)
    content = response.content
    if len(content) > MAX_PAGE_BYTES:
        raise DownloadError(f"{file.path} is larger than {MAX_PAGE_BYTES:,} bytes.")
    if git_blob_sha(content) != file.sha:
        raise DownloadError(f"{file.path} doesn't match its git hash, so the download is damaged.")
    return content


async def fetch_pages(
    client: httpx.AsyncClient,
    source: DocsSource,
    files: list[DocsFile],
    concurrency: int,
    retry_delay: float,
) -> dict[str, bytes]:
    limiter = anyio.CapacityLimiter(concurrency)
    contents: dict[str, bytes] = {}

    async def fetch_one(file: DocsFile) -> None:
        contents[file.path] = await fetch_page(client, source, file, limiter, retry_delay)

    try:
        async with anyio.create_task_group() as group:
            for file in files:
                group.start_soon(fetch_one, file)
    except ExceptionGroup as errors:
        first = errors.exceptions[0]
        if isinstance(first, DownloadError):
            raise first from None
        raise
    return contents


def remove_stale_pages(pages_dir: Path, keep: set[str]) -> int:
    removed = 0
    for path in sorted(pages_dir.rglob("*"), reverse=True):
        if path.is_file() and path.relative_to(pages_dir).as_posix() not in keep:
            path.unlink()
            removed += 1
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return removed


def save_docs(
    target: Path,
    source: DocsSource,
    licence: str,
    files: list[DocsFile],
    contents: dict[str, bytes],
) -> int:
    pages_dir = target / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    for relative, content in contents.items():
        path = page_path(pages_dir, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    removed = remove_stale_pages(pages_dir, {file.path for file in files})

    (target / "LICENSE.md").write_text(licence, encoding="utf-8")
    manifest = Manifest(
        repo=source.repo, commit=source.commit, folder=source.folder, licence="MIT", files=files
    )
    (target / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return removed


async def download_docs(
    client: httpx.AsyncClient,
    source: DocsSource,
    target: Path,
    concurrency: int = CONCURRENCY,
    retry_delay: float = RETRY_DELAY_SECONDS,
) -> DownloadResult:
    licence = await read_licence(client, source, retry_delay)
    files = await list_docs_files(client, source, retry_delay)
    changed = await anyio.to_thread.run_sync(changed_files, target / "pages", files)
    contents = await fetch_pages(client, source, changed, concurrency, retry_delay)
    removed = await anyio.to_thread.run_sync(save_docs, target, source, licence, files, contents)
    return DownloadResult(
        commit=source.commit,
        total=len(files),
        downloaded=len(contents),
        unchanged=len(files) - len(changed),
        removed=removed,
    )


def make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
        timeout=30.0,
        follow_redirects=True,
    )


async def download_with_new_client(source: DocsSource, target: Path) -> DownloadResult:
    async with make_client() as client:
        return await download_docs(client, source, target)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the pinned Umbraco docs from GitHub.")
    parser.add_argument("--commit", help="download this commit instead of the pinned one")
    args = parser.parse_args(argv)

    source = UMBRACO_CMS_17
    if args.commit:
        source = dataclasses.replace(source, commit=args.commit)

    try:
        result = asyncio.run(download_with_new_client(source, DOCS_DIR))
    except DownloadError as error:
        print(f"Download stopped: {error}", file=sys.stderr)
        return 1

    print(
        f"{source.repo} {source.folder} at {source.commit[:7]} (MIT): {result.total} pages, "
        f"{result.downloaded} downloaded, {result.unchanged} unchanged, {result.removed} removed."
    )
    print(f"Saved in {DOCS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
