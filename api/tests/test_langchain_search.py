# Tests: LangChain search experiment
# Runs only in .venv-langchain (skipped where LangChain isn't installed). The vector store reads the app's chunks table with
# its ids, urls and trails; keyword and vector results are merged so a chunk found by both comes first; the reranker's
# order is kept and chunks under the 0.55 score are dropped; and a run is scored with the same metrics as evals/run.py,
# under the experiment label "langchain".

from collections.abc import AsyncIterator, Sequence
from time import perf_counter

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

pytest.importorskip("langchain_postgres")

from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine

from evals.questions import DOCS_PREFIX, EvalQuestion
from experiments.langchain_eval import LANGCHAIN, scored
from experiments.langchain_search import Found, build, vector_store, words
from tests.conftest import TEST_DATABASE_URL
from tests.fake_voyage import direction

pytestmark = pytest.mark.anyio


class FixedEmbeddings(Embeddings):
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vector for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.vector


class ScoreReranker(BaseDocumentCompressor):
    scores: dict[str, float]

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        scored_documents = [
            Document(
                id=document.id,
                page_content=document.page_content,
                metadata={
                    **document.metadata,
                    "relevance_score": self.scores.get(document.id or "", 0.0),
                },
            )
            for document in documents
        ]
        return sorted(scored_documents, key=lambda document: -document.metadata["relevance_score"])


@pytest.fixture
async def engine() -> AsyncIterator[PGEngine]:
    engine = PGEngine.from_connection_string(TEST_DATABASE_URL)
    yield engine
    await engine.close()


def test_words_are_lowercase_letters_and_digits() -> None:
    assert words("Block List › Create\n\nUmbraco.Cms 17") == [
        "block",
        "list",
        "create",
        "umbraco",
        "cms",
        "17",
    ]


async def test_the_vector_store_reads_the_apps_chunks(
    chunks: async_sessionmaker[AsyncSession], engine: PGEngine
) -> None:
    store = await vector_store(engine, FixedEmbeddings(direction(10)))

    [nearest] = await store.asimilarity_search("anything", k=1)

    assert nearest.id == "block-list.md:2"
    assert nearest.metadata == {
        "url": "https://docs.example/block-list.md:2",
        "trail": ["Block List", "Configure"],
    }


async def test_search_merges_both_lists_and_keeps_the_reranker_order(
    chunks: async_sessionmaker[AsyncSession], engine: PGEngine
) -> None:
    reranker = ScoreReranker(
        scores={"block-grid.md:1": 0.9, "block-list.md:1": 0.7, "media.md:1": 0.2}
    )
    search = await build(engine, chunks, FixedEmbeddings(direction(30)), reranker)

    found = await search.search("upload media files")

    assert found.candidates[0].id == "media.md:1"
    assert len(found.candidates) == 4
    assert [document.id for document in found.kept] == ["block-grid.md:1", "block-list.md:1"]


def test_a_run_is_scored_like_the_app_eval() -> None:
    item = EvalQuestion(
        id="q01",
        type="how-to",
        question="How do I create a Block List?",
        expected="Create a Block List Data Type.",
        sources=[f"{DOCS_PREFIX}block-list"],
    )
    kept = Document(
        id="block-list.md:1",
        page_content="Block List",
        metadata={"url": f"{DOCS_PREFIX}block-list#create", "relevance_score": 0.8},
    )
    other = Document(id="media.md:1", page_content="Media", metadata={"url": f"{DOCS_PREFIX}media"})

    result = scored(item, Found(candidates=[other, kept], kept=[kept]), perf_counter())

    assert (result.rank5, result.rank20, result.top5_scores) == (1, 2, [0.8])
    assert LANGCHAIN.label == "langchain"
