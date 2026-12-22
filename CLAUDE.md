# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A RAG chatbot that answers questions about course transcripts. FastAPI backend (`backend/`), vanilla HTML/JS frontend (`frontend/`) served by the backend as static files, ChromaDB for vector storage, and Anthropic Claude for generation. `main.py` at the repo root is an unused stub.

## Commands

Dependencies are managed with **uv** (Python 3.13+). Always use `uv` rather than `pip` or bare `python`.

```bash
uv sync                      # install dependencies
uv add <package>             # add a dependency
./run.sh                     # start the server (http://localhost:8000, API docs at /docs)
cd backend && uv run uvicorn app:app --reload --port 8000   # same thing, manually
uv run python <file>.py      # run a Python file
```

Requires `ANTHROPIC_API_KEY` in a root-level `.env` (see `.env.example`).

## Tests

pytest, in `backend/tests/` (configured in `pyproject.toml`, which puts `backend/` on the import path, so run from the repo root). No test calls Claude or needs an API key.

```bash
uv run pytest -m "not integration and not ui"   # fast unit tests, a few seconds
uv run pytest -m integration                    # real ChromaDB in a temp dir + embedding model
uv run pytest -m ui --browser-channel chrome    # Playwright drives frontend/ with /api stubbed
uv run pytest --browser-channel chrome          # everything
uv run pytest backend/tests/test_search_tools.py::test_execute_unknown_tool   # one test
```

- Unit tests mock `anthropic` and `VectorStore`. `test_app.py` patches `rag_system.RAGSystem` before importing `app`, so importing the app loads nothing.
- The UI tests serve `frontend/` on a free port and need network access, because the page loads `marked` from a CDN. Without Chrome, run `uv run playwright install chromium` and drop `--browser-channel`.
- To record a known bug without fixing it, add a test marked `xfail(strict=True)`. Once the bug is fixed, strict mode fails that test until the marker is removed.

There is no linter or formatter configured.

## Working directory matters

The backend must be run from `backend/`. Imports are flat (`from config import config`, not package imports), and paths are relative to that directory: `CHROMA_PATH = "./chroma_db"` (so data lands in `backend/chroma_db/`), docs are loaded from `../docs`, and the frontend is mounted from `../frontend`.

## Architecture

```
+------------------------------+
| frontend/                    |
| index.html, script.js        |
+------------------------------+
     |  POST /api/query                 ^
     |  {query, session_id}             | {answer, sources, session_id}
     v                                  |
+------------------------------+        |        +-------------------------+
| app.py  (FastAPI)            |--------+        | docs/*.txt              |
| startup: add_course_folder() |                 +-------------------------+
+------------------------------+                              |
     |                                                        v
     v                                           +-------------------------+
+------------------------------+  Course, chunks | document_processor.py   |
| rag_system.py  (RAGSystem)   |<----------------| parse headers, chunk    |
|                              |                 +-------------------------+
|                              |    history      +-------------------------+
|                              |<--------------->| session_manager.py      |
+------------------------------+                 | in-memory, per session  |
     |                                           +-------------------------+
     v
+------------------------------+  (1) query + tools       +------------+
| ai_generator.py              |------------------------->|            |
|                              |<-------------------------|            |
|                              |      tool_use request    | Claude API |
|                              |  (2) tool results,       |            |
|                              |   tool_choice=none ----->|            |
|                              |<-------------------------|            |
+------------------------------+      final answer        +------------+
     |  execute tool
     v
+------------------------------+
| search_tools.py              |
| ToolManager                  |
|   -> CourseSearchTool        |
|      (keeps last_sources)    |
+------------------------------+
     |  search(query, course_name, lesson_number)
     v
+------------------------------+
| vector_store.py              |
+------------------------------+
     |
     v
+----------------------------------------------------+
| ChromaDB   backend/chroma_db/   (all-MiniLM-L6-v2) |
|                                                    |
|  course_catalog   fuzzy course name -> exact title |
|  course_content   chunks, filter by course/lesson  |
+----------------------------------------------------+
```

**Query flow:** `POST /api/query` (`app.py`) → `RAGSystem.query()` (`rag_system.py`) → `AIGenerator.generate_response()` (`ai_generator.py`) → Claude.

**Retrieval is tool-based, not pre-retrieval.** The query is not searched up front. Claude is given a `search_course_content` tool (`search_tools.py`) and decides whether to call it; the system prompt tells it to search only for course-specific questions, at most once. `AIGenerator` supports a single round of tool use: after executing the tool calls it makes a second API call with the same `tools` but `tool_choice: {"type": "none"}`, so Claude cannot search again. Keep the tools list identical between the two calls: thinking blocks in the history are bound to it, and the API returns a 400 if it changes. The model (`claude-sonnet-5-5`) rejects `temperature`, and responses can contain `thinking` blocks, so read text via `_extract_text()` rather than `content[0].text`. Sources shown in the UI are collected as a side effect: `CourseSearchTool` stores `last_sources` (deduplicated `{label, url}` dicts, the URL being the lesson link or else the course link from `course_catalog`) during formatting, and `RAGSystem` reads and resets them through `ToolManager` after each query.

New tools: subclass `Tool` (`get_tool_definition()` returning an Anthropic tool schema, plus `execute(**kwargs)`) and register it with `tool_manager` in `RAGSystem.__init__`.

**Two ChromaDB collections** (`vector_store.py`). ChromaDB rejects `None` metadata values, so `_without_none()` drops them; a missing key reads back as `None` via `.get()`.
- `course_catalog`: one entry per course; the embedded document is only the course title, id is the title, and lessons are stored as a JSON string in `lessons_json` (Chroma metadata can't hold nested lists). Used by `_resolve_course_name()` to map a fuzzy name like "MCP" to the exact title via vector similarity.
- `course_content`: text chunks with `course_title`, `lesson_number`, and `chunk_index` metadata. `search()` resolves the course name first, then queries this collection with a `where` filter.

Course title is the unique key across both collections.

**Ingestion:** on startup, `app.py` calls `add_course_folder("../docs")`, which skips courses whose title is already in the catalog. Changing a document therefore has no effect until `backend/chroma_db/` is deleted (or `clear_existing=True` is passed). `document_processor.py` expects this format:

```
Course Title: <title>
Course Link: <url>
Course Instructor: <name>

Lesson 0: <lesson title>
Lesson Link: <url>
<lesson text...>
```

Text is split into sentence-based chunks of `CHUNK_SIZE` characters with `CHUNK_OVERLAP` overlap. The context prefix is inconsistent: for most lessons only the first chunk gets `Lesson N content: `, but every chunk of the final lesson gets `Course <title> Lesson N content: ` (two separate code paths in `process_course_document`).

**Sessions** (`session_manager.py`) are in memory only and lost on restart. History is kept to `MAX_HISTORY` exchanges and passed to Claude as text appended to the system prompt, not as prior `messages`.

All tunables (model, embedding model, chunk size, result count, history length) live in `backend/config.py`.
