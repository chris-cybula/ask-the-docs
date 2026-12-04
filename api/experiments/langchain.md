# LangChain search vs the hand-written search

The app's search pipeline was rebuilt with LangChain's ready-made parts (`langchain_search.py`) and run on the same 50 eval questions (`langchain_eval.py`).

| Part | App (`app/search`) | LangChain |
| --- | --- | --- |
| Vector search | SQL on `chunks` with pgvector | `PGVectorStore` on the same `chunks` table |
| Keyword search | Postgres full-text search (stemming, heading weight, docs stop words) | `BM25Retriever` in memory (rank_bm25) |
| Merge | RRF (Reciprocal Rank Fusion), k = 60 | `EnsembleRetriever`, RRF, k = 60 |
| Rerank | Voyage rerank-3 through the app's client | `VoyageAIRerank` (rerank-3) |

## Results

| | App | LangChain |
| --- | --- | --- |
| Hit rate @5 | 100% | 100% |
| MRR @5 (Mean Reciprocal Rank) | 0.94 | 0.94 |
| Hit rate @20 | 100% | 100% |
| MRR @20, before rerank | 0.78 | 0.84 |
| Not covered → "I don't know" | 60% | 60% |
| Code (lines without comments) | 371 | 78 |

After rerank the right page sits at the same rank in both for every question. Before rerank, BM25 put the right page a little higher than Postgres full-text search on 10 questions and lower on 5, but the reranker evens that out. Time per question isn't compared: the app's eval waits for its pacer, and the LangChain run paused between questions instead.

## What LangChain hides

- **Budget and rate limits.** LangChain's Voyage client has no token budget and no pacer. The app reserves tokens before every call and stops at the budget, and paces calls to stay inside the free tier.
- **Failures.** If Voyage is down, the app falls back to keyword results or the hybrid order with a note. The LangChain chain just raises an error.
- **"I don't know" links.** The app keeps the best chunks under the rerank threshold to point at the nearest pages. LangChain's reranker returns only a ranked list, so the cut-off and anything after it are your own code.
- **Tracing and timings.** The app traces each step in Langfuse and reports how long each took on the chat screen. LangChain would need its own callbacks (or LangSmith).
- **The keyword index.** BM25 is rebuilt in memory from every chunk at start-up, and its word splitting is a plain function. Postgres keeps a stored index and stems words ("publishing" finds "published").
- **Dependencies.** `langchain-postgres` pins an older pgvector than the app, so the experiment needs its own venv, and `langchain-community` is being retired.

## When to use LangChain

- To try an idea quickly: a working hybrid search with rerank took about 80 lines, and swapping a part is one line.
- When a team already uses it, or to switch between many providers behind one interface.

## When not to

- In a product that has to control cost, failures and tracing, as this app does. Those parts are most of the hand-written code, and with LangChain they'd still have to be written around it.
- When the parts are few and stable: here that's one database, one embedding model and one reranker.
