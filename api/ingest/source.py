# Docs source
# The docs the app answers from: Umbraco CMS 17 (LTS) in umbraco/UmbracoDocs, pinned to one commit so every ingest and eval sees the same pages,
# and the docs.umbraco.com address each page is published at.

from dataclasses import dataclass


@dataclass(frozen=True)
class DocsSource:
    repo: str

    commit: str

    folder: str

    site_url: str

    licence_file: str = "LICENSE.md"


UMBRACO_CMS_17 = DocsSource(
    repo="umbraco/UmbracoDocs",
    commit="b615ee36af43e327dd809596b38c5ade6124bc3c",
    folder="17/umbraco-cms",
    site_url="https://docs.umbraco.com/umbraco-cms/17.latest",
)
