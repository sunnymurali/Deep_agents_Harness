# deep_agents_research

Upload one document (PDF, DOCX, TXT/MD, CSV, XLSX), ask questions in a chat UI, and watch every step the agent takes.
The agent is the LangChain Deep Agents implementation from `Langchain_deep_agents.ipynb`: same ingest, same tools
(`search_doc`, `read_unit`, `describe_tables`, `run_sql`, `give_answer`, plus `outline`), same evidence check.

## Two answer types

| Type | What you get |
|---|---|
| **summary** | A verbose prose answer (Markdown). Evidence is optional, but any quote given is verified. |
| **structured** | A JSON object that must validate against the JSON Schema you send. Invalid results are rejected and sent back to the agent (up to 2 times). Every fact needs verified evidence. |

## Run

```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # fill in the model settings
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Tests (no tokens used, the model is scripted): `pytest`.

## API (6 endpoints; 3 are essential)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/documents` | **Upload** (multipart `file`). 415 unsupported type, 413 too big, 422 unreadable |
| POST | `/api/documents/{id}/ask` | **Ask**. Body `{question, mode: "summary"\|"structured", output_schema}`. Streams Server-Sent Events |
| DELETE | `/api/documents/{id}` | **Delete** |
| GET | `/api/documents` | List documents |
| GET | `/api/documents/{id}` | Document details (units, tables, warnings) |
| GET | `/api/health` | Model/Langfuse status |

`ask` events (`data: {json}` lines): `start`, `trace`, `model`, `tool_call`, `tool_result` (`rejected`/`error` flags),
`answer`, `error`, `done` (tokens, cost, counts).

## Scanned PDFs (OCR engines)

A PDF with scanned pages (an image and no text layer) is read by an **OCR / layout engine** when one is configured; everything
else uses the built-in parsers. Without an engine the app works as before and tells you which pages had no text.

Turn on Azure AI Content Understanding by setting, in `.env`: `AZURE_CU_ENDPOINT`, `AZURE_CU_KEY` (see `.env.example`).
`OCR_MODE`: `auto` (default, only PDFs with scanned pages), `always` (every PDF), `off`.

- The whole file goes to the engine, so every page of a document comes from one source. Tables arrive as Markdown pipe rows,
  so `search_doc`, `read_unit` and the evidence check work on them.
- The engine's raw result (words with boxes, tables, page sizes) is kept in `data/uploads/<id>/cache/`. A restart reads it from
  there and does not pay for the file again. It is also what the page-highlighting step will use.
- If the engine fails on a PDF that has some text, the text pages are kept and a warning lists the pages that were not read.

**Adding another engine** (Document Intelligence, Mistral OCR, Tesseract, ...): write a class in `app/engines/` with `name` and
`parse(path, cache_dir) -> list[Page]` (the contract is in `engines/base.py`), add a `from_env(env)` that returns `None` when it is
not configured, and register it in `ENGINES` in `engines/__init__.py`. Choose it with `OCR_ENGINE=<name>`. Nothing else changes.

## Security note
Local use only: there is no authentication, and uploaded files are stored under `data/`. Bind to 127.0.0.1.
SQL runs in a locked DuckDB (no file or network access). Never commit `.env`.
