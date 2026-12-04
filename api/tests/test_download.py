# Tests: docs download
# Against a fake GitHub: only the folder's Markdown is saved with the licence and manifest, unchanged pages aren't fetched again,
# removed pages are deleted, and a non-MIT licence, a damaged file, an unsafe path or a cut-short file list stop the download.

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ingest import download
from ingest.download import DownloadError, LicenceError, download_docs, git_blob_sha
from ingest.source import DocsSource

pytestmark = pytest.mark.anyio

COMMIT = "abc1234def5678"

SOURCE = DocsSource(
    repo="umbraco/UmbracoDocs",
    commit=COMMIT,
    folder="17/umbraco-cms",
    site_url="https://docs.umbraco.com/umbraco-cms/17.latest",
)

MIT = b"# The MIT License (MIT) #\n\nCopyright (c) 2013-present Umbraco\n"

RAW_PREFIX = f"/umbraco/UmbracoDocs/{COMMIT}/"

REPO_FILES = {
    "17/umbraco-cms/README.md": b"# Umbraco CMS\n",
    "17/umbraco-cms/SUMMARY.md": b"# Table of contents\n",
    "17/umbraco-cms/get-started/installation.md": b"# Installation\n",
    "17/umbraco-cms/.gitbook/assets/logo.png": b"\x89PNG",
    "18/umbraco-cms/README.md": b"# Umbraco CMS 18\n",
}


class FakeGitHub:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = dict(files)
        self.licence = MIT
        self.truncated = False
        self.damaged: dict[str, bytes] = {}
        self.statuses: dict[str, list[int]] = {}
        self.requests: list[httpx.URL] = []

    def tree(self) -> dict[str, Any]:
        entries: list[dict[str, Any]] = [{"path": "17", "type": "tree", "sha": "tree-sha"}]
        entries += [
            {"path": path, "type": "blob", "sha": git_blob_sha(content), "size": len(content)}
            for path, content in self.files.items()
        ]
        return {"sha": COMMIT, "tree": entries, "truncated": self.truncated}

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request.url)
        path = request.url.path.removeprefix(RAW_PREFIX)
        if self.statuses.get(path):
            return httpx.Response(self.statuses[path].pop(0))
        if request.url.host == "api.github.com":
            return httpx.Response(200, json=self.tree())
        if path == "LICENSE.md":
            return httpx.Response(200, content=self.licence)
        if path in self.files:
            return httpx.Response(200, content=self.damaged.get(path, self.files[path]))
        return httpx.Response(404)

    def page_requests(self) -> list[str]:
        return [
            url.path.removeprefix(f"{RAW_PREFIX}17/umbraco-cms/")
            for url in self.requests
            if url.host == "raw.githubusercontent.com" and not url.path.endswith("/LICENSE.md")
        ]


@pytest.fixture
def github() -> FakeGitHub:
    return FakeGitHub(REPO_FILES)


async def run_download(github: FakeGitHub, target: Path) -> download.DownloadResult:
    async with httpx.AsyncClient(transport=httpx.MockTransport(github.handle)) as client:
        return await download_docs(client, SOURCE, target, retry_delay=0)


def saved_pages(target: Path) -> set[str]:
    pages = target / "pages"
    return {path.relative_to(pages).as_posix() for path in pages.rglob("*") if path.is_file()}


def is_empty(folder: Path) -> bool:
    return not any(folder.iterdir())


def test_git_blob_sha_matches_git() -> None:
    assert git_blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


async def test_saves_only_the_folders_markdown_with_licence_and_manifest(
    github: FakeGitHub, tmp_path: Path
) -> None:
    result = await run_download(github, tmp_path)

    assert saved_pages(tmp_path) == {"README.md", "SUMMARY.md", "get-started/installation.md"}
    assert (tmp_path / "pages" / "README.md").read_bytes() == b"# Umbraco CMS\n"
    assert (tmp_path / "LICENSE.md").read_text(encoding="utf-8").startswith("# The MIT License")
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["commit"] == COMMIT
    assert manifest["folder"] == "17/umbraco-cms"
    assert manifest["licence"] == "MIT"
    assert {file["path"] for file in manifest["files"]} == saved_pages(tmp_path)
    assert result.model_dump() == {
        "commit": COMMIT,
        "total": 3,
        "downloaded": 3,
        "unchanged": 0,
        "removed": 0,
    }


async def test_a_second_run_fetches_only_changed_pages_and_removes_gone_ones(
    github: FakeGitHub, tmp_path: Path
) -> None:
    await run_download(github, tmp_path)
    github.requests.clear()
    github.files["17/umbraco-cms/README.md"] = b"# Umbraco CMS, updated\n"
    github.files["17/umbraco-cms/fundamentals/backoffice.md"] = b"# Backoffice\n"
    del github.files["17/umbraco-cms/get-started/installation.md"]

    result = await run_download(github, tmp_path)

    assert sorted(github.page_requests()) == ["README.md", "fundamentals/backoffice.md"]
    assert saved_pages(tmp_path) == {"README.md", "SUMMARY.md", "fundamentals/backoffice.md"}
    assert not (tmp_path / "pages" / "get-started").exists()
    assert (tmp_path / "pages" / "README.md").read_bytes() == b"# Umbraco CMS, updated\n"
    assert (result.downloaded, result.unchanged, result.removed) == (2, 1, 1)


async def test_a_licence_that_isnt_mit_stops_before_anything_is_saved(
    github: FakeGitHub, tmp_path: Path
) -> None:
    github.licence = b"# Creative Commons Attribution-NonCommercial 4.0\n"

    with pytest.raises(LicenceError, match="isn't MIT licensed"):
        await run_download(github, tmp_path)

    assert is_empty(tmp_path)


async def test_a_damaged_page_stops_the_download(github: FakeGitHub, tmp_path: Path) -> None:
    github.damaged["17/umbraco-cms/SUMMARY.md"] = b"# Something else\n"

    with pytest.raises(DownloadError, match="doesn't match its git hash"):
        await run_download(github, tmp_path)


async def test_a_path_outside_the_folder_is_refused(github: FakeGitHub, tmp_path: Path) -> None:
    github.files["17/umbraco-cms/../../outside.md"] = b"# Outside\n"

    with pytest.raises(DownloadError, match="points outside the docs folder"):
        await run_download(github, tmp_path / "docs")

    assert not (tmp_path / "outside.md").exists()


async def test_a_cut_short_file_list_stops_the_download(github: FakeGitHub, tmp_path: Path) -> None:
    github.truncated = True

    with pytest.raises(DownloadError, match="cut the file list"):
        await run_download(github, tmp_path)


async def test_busy_answers_are_retried(github: FakeGitHub, tmp_path: Path) -> None:
    github.statuses["17/umbraco-cms/README.md"] = [503, 429]

    result = await run_download(github, tmp_path)

    assert result.downloaded == 3
    assert github.page_requests().count("README.md") == 3


async def test_a_missing_page_isnt_retried(github: FakeGitHub, tmp_path: Path) -> None:
    github.statuses["17/umbraco-cms/README.md"] = [404]

    with pytest.raises(DownloadError, match="answered 404"):
        await run_download(github, tmp_path)

    assert github.page_requests().count("README.md") == 1


def test_the_command_reports_what_it_saved(
    github: FakeGitHub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(download, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(
        download,
        "make_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(github.handle)),
    )

    exit_code = download.main(["--commit", COMMIT])

    assert exit_code == 0
    assert "3 pages, 3 downloaded, 0 unchanged, 0 removed" in capsys.readouterr().out


def test_the_command_explains_why_it_stopped(
    github: FakeGitHub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    github.licence = b"# All rights reserved\n"
    monkeypatch.setattr(download, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(
        download,
        "make_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(github.handle)),
    )

    exit_code = download.main(["--commit", COMMIT])

    assert exit_code == 1
    assert "Download stopped" in capsys.readouterr().err
