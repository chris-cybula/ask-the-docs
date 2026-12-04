# LangChain search experiment
# The app's search pipeline (app/search) rebuilt from LangChain's ready-made parts, to compare the two on the same eval set:
# PGVectorStore (langchain-postgres) reads the app's own chunks table, so it uses the same Postgres and the same voyage-4
# vectors with nothing copied or re-embedded; BM25Retriever (rank_bm25, built in memory from every chunk at start-up)
# stands in for the app's Postgres full-text search; EnsembleRetriever merges the two lists with RRF (Reciprocal Rank
# Fusion, k=60, equal weights), the same merge the app uses; and VoyageAIRerank reranks the top 20 with rerank-3. The app's
# settings are kept (30 from each search, 20 candidates, keep 5 scoring at least 0.55), so only the parts differ.
# Differences LangChain hides: BM25 has no stemming, heading weight or stop words, and splits words its own way (here:
# lowercase letters and digits); the vector store opens its own connection pool; and the Voyage calls go through
# LangChain's Voyage client, so they skip the app's Voyage budget guard and pacer (experiments/langchain_eval.py paces
# them). Needs .venv-langchain (requirements-experiments.txt): langchain-postgres pins an older pgvector than the app.

import re
from dataclasses import dataclass

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_postgres import PGEngine, PGVectorStore
from langchain_voyageai import VoyageAIEmbeddings, VoyageAIRerank
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.search.hybrid import EACH_LIMIT, RRF_K
from app.search.rerank import RERANK_CANDIDATES, RERANK_KEEP, RERANK_THRESHOLD
from app.tables import EMBEDDING_DIMENSIONS
from app.voyage import EMBEDDING_MODEL, RERANK_MODEL

WORD = re.compile(r"[a-z0-9]+")

CHUNKS_SQL = text("SELECT id, url, trail, text FROM chunks ORDER BY id")


@dataclass(frozen=True)
class Found:
    candidates: list[Document]

    kept: list[Document]


def words(chunk_text: str) -> list[str]:
    return WORD.findall(chunk_text.lower())


def chunk_document(chunk_id: str, url: str, trail: list[str], chunk_text: str) -> Document:
    return Document(id=chunk_id, page_content=chunk_text, metadata={"url": url, "trail": trail})


def score_of(document: Document) -> float:
    return float(document.metadata.get("relevance_score", 0.0))


class LangChainSearch:
    def __init__(self, retriever: BaseRetriever, reranker: BaseDocumentCompressor) -> None:
        self.retriever = retriever
        self.reranker = reranker

    async def search(self, question: str) -> Found:
        merged = await self.retriever.ainvoke(question)
        candidates = merged[:RERANK_CANDIDATES]
        reranked = await self.reranker.acompress_documents(candidates, question)
        kept = [document for document in reranked if score_of(document) >= RERANK_THRESHOLD]
        return Found(candidates=candidates, kept=kept[:RERANK_KEEP])


async def load_documents(sessions: async_sessionmaker[AsyncSession]) -> list[Document]:
    async with sessions() as session:
        rows = await session.execute(CHUNKS_SQL)
        return [chunk_document(row.id, row.url, list(row.trail), row.text) for row in rows]


async def vector_store(engine: PGEngine, embeddings: Embeddings) -> PGVectorStore:
    return await PGVectorStore.create(
        engine,
        embedding_service=embeddings,
        table_name="chunks",
        content_column="text",
        embedding_column="embedding",
        id_column="id",
        metadata_columns=["url", "trail"],
        metadata_json_column=None,
        k=EACH_LIMIT,
    )


async def build(
    engine: PGEngine,
    sessions: async_sessionmaker[AsyncSession],
    embeddings: Embeddings,
    reranker: BaseDocumentCompressor,
) -> LangChainSearch:
    store = await vector_store(engine, embeddings)
    keyword = BM25Retriever.from_documents(
        await load_documents(sessions), preprocess_func=words, k=EACH_LIMIT
    )
    ensemble = EnsembleRetriever(
        retrievers=[keyword, store.as_retriever(search_kwargs={"k": EACH_LIMIT})],
        weights=[1.0, 1.0],
        c=RRF_K,
    )
    return LangChainSearch(ensemble, reranker)


def voyage_parts(api_key: str) -> tuple[Embeddings, BaseDocumentCompressor]:
    embeddings = VoyageAIEmbeddings(
        model=EMBEDDING_MODEL,
        output_dimension=EMBEDDING_DIMENSIONS,
        voyage_api_key=SecretStr(api_key),
    )
    reranker = VoyageAIRerank(model=RERANK_MODEL, voyage_api_key=SecretStr(api_key))
    return embeddings, reranker
