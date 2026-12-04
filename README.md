# Ask the Docs

A chat app that answers questions about technical documentation and shows where every answer came from. It finds the right sections with hybrid search and reranking, writes the answer only from them, and says "I don't know" when the docs don't cover the question.

## Video
https://github.com/user-attachments/assets/326356bb-4012-4ce5-90fd-e35cff69aec9

A short walk-through: the welcome screen and the Umbraco docs it searches, a question answered with numbered citations, pointing at citations and source cards and opening a cited section in the docs, the pipeline's search, rerank and answer steps, rating an answer, and "I don't know" with the closest pages on a question the docs don't cover.

## What it does
- Ask a question in plain words about the Umbraco CMS 17 docs and get an answer that streams in word by word
- Every claim is cited: each citation links to the exact docs section, and citations are checked against the sections that were actually found
- A sources panel lists the sections used, each with its heading trail, a short snippet and a link to docs.umbraco.com
- Says "I don't know" when the docs don't cover the question, with links to the closest pages, instead of guessing
- Refuses off-topic questions and ignores instructions hidden in a question or in the docs
- Finds both meaning and exact names: vector search for what a question means, keyword search for class names, config keys and commands
- Agentic search for questions with two parts (a separate `POST /ask/agent` endpoint): the AI searches the docs several times, rewriting its query, before it answers
- Thumbs up or down on every answer, with an optional comment, and a comment box on "I don't know" replies
- Built for GitBook-style Markdown docs pinned to one commit: they're downloaded, split into chunks and embedded once, and later runs only process what changed

## Tech stack
<a name="tech-python"><img align="texttop" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
<a name="tech-fastapi"><img align="texttop" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"></a>
<a name="tech-sqlalchemy"><img align="texttop" src="https://img.shields.io/badge/SQLAlchemy-D71F00?style=flat-square&logo=sqlalchemy&logoColor=white" alt="SQLAlchemy"></a>
<a name="tech-postgresql"><img align="texttop" src="https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white" alt="PostgreSQL"></a>
<a name="tech-pgvector"><img align="texttop" src="https://img.shields.io/badge/pgvector-336791?style=flat-square" alt="pgvector"></a>
<a name="tech-typescript"><img align="texttop" src="https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript"></a>
<a name="tech-react"><img align="texttop" src="https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB" alt="React"></a>
<a name="tech-next-js"><img align="texttop" src="https://img.shields.io/badge/Next.js-000000?style=flat-square&logo=nextdotjs&logoColor=white" alt="Next.js"></a>
<a name="tech-claude-api"><img align="texttop" src="https://img.shields.io/badge/Claude_API-D97757?style=flat-square&logo=anthropic&logoColor=white" alt="Claude API"></a>
<a name="tech-voyage-ai"><img align="texttop" src="https://img.shields.io/badge/Voyage_AI-5A4FCF?style=flat-square" alt="Voyage AI"></a>
<a name="tech-langfuse"><img align="texttop" src="https://img.shields.io/badge/Langfuse-0A0A0A?style=flat-square" alt="Langfuse"></a>
<a name="tech-pytest"><img align="texttop" src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest"></a>
<a name="tech-github-actions"><img align="texttop" src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="GitHub Actions"></a>
<a name="tech-docker"><img align="texttop" src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker"></a>

## Architecture

Click the diagram to open the interactive version: click a box to see only what touches it, and use the tabs to walk through each flow step by step.

<a href="https://chris-cybula.github.io/ask-the-docs/architecture/"><img src="assets/architecture.svg" alt="Ask the Docs architecture: chat page, API, hybrid search, reranking, Voyage and Claude guards, Postgres with pgvector, the ingest pipeline and the evals"></a>

- **Load the docs:** `ingest.download` fetches the docs from GitHub at a pinned commit, `ingest.parse` splits the 549 pages listed in the docs' SUMMARY.md into 3,747 sections with their docs.umbraco.com links (8 are link-only index pages with no text, so 541 pages are searchable), `ingest.chunk` packs them into 4,280 chunks of at most 400 tokens with a 50-token overlap (tokens estimated as characters ÷ 4), and `ingest.embed` turns each chunk into 1,024 numbers with Voyage AI's voyage-4 and saves it in Postgres with pgvector (HNSW) and a full-text index. Later runs only fetch and embed what changed.
- **Ask a question:** `POST /ask/stream` checks the question, runs vector and keyword search side by side and merges them with Reciprocal Rank Fusion, has Voyage's reranker keep the best 5 chunks, and streams Claude's answer back with the sources. Every answer is saved with its chunks and cost.
- **No good answer:** the app says "I don't know" in four places: before searching (junk questions), after reranking when nothing scores high enough (no Claude call at all), when Claude answers with the prompt's not-covered sentence, and after the answer when no citation matches a chunk that was sent (made-up citations are removed first).
- **Voyage and Claude guards:** the only ways the app calls Voyage AI and Claude. Each reserves the worst case of a call before sending it and refuses the call if it could pass the budget, then logs the real tokens and cost. Voyage is capped at its 200 million free tokens and paced to the account's rate limits; Claude has a monthly budget. Every question the app answers is traced in Langfuse when its keys are set, inside a monthly cap that keeps it on the free plan.
- **Agentic search:** for hard questions Claude gets a `search_docs` tool that runs the same hybrid search and rerank, and may search up to 4 times before it answers.

## Evals
A fixed set of real questions with expected answers written from the docs, run through the whole app. Search is scored on whether the right page comes back, answers are graded by a stronger model against the expected answers, and a separate set of off-topic and prompt-injection questions checks the guardrails.

<!-- eval-table:start -->
| Metric | Baseline |
| --- | --- |
| Right page in the top 5 (hit rate @5) | 100% |
| Rank of the right page (MRR @5, 1 = always first) | 0.94 |
| Right page in the top 20 before reranking | 100% |
| Answers judged correct | 86% |
| Answers judged partly right | 14% |
| Answers judged wrong | 0% |
| Questions the docs don't cover answered "I don't know" | 100% |
| Citations pointing at an expected page | 70% |
| Prompt-injection and off-topic cases passed | 14 of 15 |
| Median time to the first word | 0.7 s |
| Cost of the whole run (answers and judge) | $0.10 |

50 questions (45 answerable, the rest not covered by the docs) and 15 attack cases. Answers by claude-haiku-5-5 with prompt answer-v2, search by voyage-4 and rerank-3, graded by claude-sonnet-5-5 with rubric judge-v1.
<!-- eval-table:end -->

**In CI:** every pull request runs Ruff, mypy and the API tests (about 430, on a real Postgres with pgvector, with fake Voyage and Claude), ESLint, Stylelint, TypeScript, Prettier and a production build of the web app, and a free retrieval eval. The docs are loaded as text only (no embeddings, no AI key) and the 50 questions go through keyword search alone; the build fails if the right page is in the top 5 for fewer than 70% of the answerable questions (78% today), in the top 20 for fewer than 80% (84% today), or MRR @5 drops below 0.5 (0.60 today). Adding the `run-ai-evals` label runs the paid eval once: 16 fixed questions through keyword search, the reranker, Claude's answer and the judge, in about 20 minutes on Voyage's free tier and under a $0.50 Claude budget; its keys come from the `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY` repository secrets. Both runs are kept as build artifacts.

### Experiments
Each change is measured against the app's setup (hybrid search, the reranker, 400-token chunks, voyage-4, Claude Haiku 5.5) on the same 50 questions. Search-only runs make no Claude calls.

| Change | Right page in the top 5 | MRR @5 | Other effects |
|--------|-------------------------|--------|---------------|
| Hybrid search → vector search only | 100% → 100% | 0.94 → 0.94 | Before reranking, MRR @20 0.78 → 0.93 |
| Hybrid search → keyword search only | 100% → 78% | 0.94 → 0.72 | Right page in the top 20: 100% → 84% |
| Reranker → none, top 5 of hybrid search | 100% → 98% | 0.94 → 0.78 | No score cut-off, so uncovered questions are never refused before Claude |
| Chunks of 400 → 250 tokens | 100% → 100% | 0.94 → 0.94 | |
| Chunks of 400 → 600 tokens | 100% → 100% | 0.94 → 0.95 | Uncovered questions refused at the cut-off: 60% → 80% |
| voyage-4 → voyage-4-lite embeddings | 100% → 100% | 0.94 → 0.94 | Before reranking, MRR @20 0.78 → 0.76 |
| Hand-written search → LangChain's parts | 100% → 100% | 0.94 → 0.94 | 371 → 78 lines of code, without the budget, rate limits, fallbacks or tracing |
| Claude Haiku 5.5 → Claude Sonnet 5.5 for answers | | | Judged correct 86% → 92%, answer cost per run $0.015 → $0.35 |
| Plain answers → agentic search, on the 7 questions that need two pages | | | Judged correct 4 → 6 of 7, answer cost about $0.0004 → $0.0008 a question |

The reranker does most of the work: after it, vector, hybrid and LangChain search land the right page at the same rank, and chunk size or the lighter embedding model barely matter. Keyword search alone misses pages whose words differ from the question, and without the reranker the right page drops lower and the score cut-off that sends "I don't know" without calling Claude is lost.

Sonnet answered 6 points more questions fully right for about 23 times the cost, so answers stay on Haiku. The agent fixed two of the three partly right answers among the questions that need two pages, by searching again for the second part. Single-topic questions gain nothing from it, so it's a separate endpoint for questions with two parts (`POST /ask/agent`).

## Cost and speed
Loading the docs makes no Claude calls. Embedding all 4,280 chunks takes about 0.8 million Voyage tokens, well inside the 200 million free ones, so it costs nothing. On Voyage's free tier (3 requests and 10,000 tokens a minute) the first run takes about an hour and a half; later runs only send the chunks that changed.

Each question makes one small Voyage call to embed it, one rerank call and one Claude Haiku 5.5 call. A question with no good match stops after reranking, so it never reaches Claude.

## How to run
You need Docker Desktop, Python 3.12, Node.js 22, a Voyage AI key (the free tier is enough) and an Anthropic API key. The commands are for PowerShell, from the repo root.

1. Start Postgres with pgvector on port 5433:

   ```powershell
   docker compose up -d --wait db
   ```

2. Set up the API:

   ```powershell
   cd api
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements-dev.txt
   Copy-Item .env.example .env
   ```

   Put your keys after `VOYAGE_API_KEY=` and `ANTHROPIC_API_KEY=` in `api/.env`. `api/.env` is git-ignored, and its values win over environment variables. The Langfuse keys are optional; without them nothing is traced.

3. Create the tables:

   ```powershell
   .venv\Scripts\python.exe -m alembic upgrade head
   ```

4. Load the docs: download the pages at the pinned commit, split them into sections and chunks, and embed the chunks. `--dry-run` shows what the embed would send and how much of the budget it would use, without calling Voyage. On Voyage's free tier the first embed takes about an hour and a half, and a stopped run carries on where it left off.

   ```powershell
   .venv\Scripts\python.exe -m ingest.download
   .venv\Scripts\python.exe -m ingest.parse
   .venv\Scripts\python.exe -m ingest.chunk
   .venv\Scripts\python.exe -m ingest.embed --dry-run
   .venv\Scripts\python.exe -m ingest.embed
   ```

5. Start the API on http://127.0.0.1:8001:

   ```powershell
   .venv\Scripts\python.exe -m fastapi dev app\main.py --port 8001
   ```

6. In a second terminal, start the chat page on http://127.0.0.1:3001:

   ```powershell
   cd web
   npm install
   npm run dev
   ```

7. Open http://127.0.0.1:3001 and ask a question about the Umbraco CMS 17 docs.

Run the tests and the evals from `api/`. The tests use their own `ask_the_docs_test` database and make no paid calls. The retrieval eval embeds the 50 questions and reranks the results, inside Voyage's free tokens. `--mode full` also has Claude answer and grade them, for about $0.10: it prints its estimate and stops, and starts only with `--yes`:

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m evals.run
.venv\Scripts\python.exe -m evals.run --mode full --yes
```

## License
MIT, see [LICENSE](LICENSE).
