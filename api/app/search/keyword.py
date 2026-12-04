# Keyword search
# Finds the chunks whose words match the question through the Postgres full-text index (chunks.search_vector, GIN),
# ranked by ts_rank_cd, where heading matches (weight A) count more than text matches (weight B), chunks with more of the
# question's words count more, and words close together count more than scattered ones. The question is read with
# websearch_to_tsquery, which accepts any user text ("quoted phrases", -excluded words, stray symbols) without errors.
# websearch_to_tsquery joins every word with AND, so a full question like "What goes in umbraco-package.json?" would only
# match chunks containing every word; the words and phrases are joined with OR instead, while -excluded words stay required
# to be absent. "umbraco" is dropped as a docs stop word: it appears in about 60% of chunks, so it says nothing about which
# chunk fits but lifts long chunks that repeat it; it stays when it is the only word or part of a quoted phrase.
# Code-name separators are turned into spaces first, the same way the index was built, so "appsettings.json",
# "appsettings" and "Umbraco.Cms.Core" all match. A question with no searchable words (empty, symbols only or only stop
# words like "what is the") or only excluded words matches nothing.

import re
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.tables import SEARCH_CONFIG

DEFAULT_LIMIT = 20

QUESTION_SEPARATORS = re.compile(r"[./\\~@]|(?<=\w)-(?=\w)")

DOCS_STOP_WORDS = frozenset({"'umbraco'"})

PARSE_SQL = text("SELECT websearch_to_tsquery(CAST(:config AS regconfig), :question)::text")

SEARCH_SQL = text(
    """
    SELECT chunks.id, ts_rank_cd(chunks.search_vector, query) AS score
    FROM chunks, CAST(:query AS tsquery) AS query
    WHERE chunks.search_vector @@ query
    ORDER BY score DESC, chunks.id
    LIMIT :limit
    """
)


@dataclass(frozen=True)
class KeywordHit:
    chunk_id: str
    score: float


def search_text(question: str) -> str:
    return QUESTION_SEPARATORS.sub(" ", question).strip()


def any_word_query(parsed: str) -> str:
    parts = [part.strip() for part in parsed.split(" & ") if part.strip()]
    wanted = [part for part in parts if not part.startswith("!")]
    excluded = [part for part in parts if part.startswith("!")]
    useful = [part for part in wanted if part not in DOCS_STOP_WORDS]
    wanted = useful or wanted
    if not wanted:
        return ""
    query = " | ".join(wanted)
    if excluded:
        query = f"( {query} ) & " + " & ".join(excluded)
    return query


async def keyword_search(
    session: AsyncSession, question: str, limit: int = DEFAULT_LIMIT
) -> list[KeywordHit]:
    query_text = search_text(question)
    if not query_text or limit < 1:
        return []
    parsed = await session.scalar(PARSE_SQL, {"config": SEARCH_CONFIG, "question": query_text})
    query = any_word_query(parsed or "")
    if not query:
        return []
    rows = await session.execute(SEARCH_SQL, {"query": query, "limit": limit})
    return [KeywordHit(chunk_id=row.id, score=float(row.score)) for row in rows]
