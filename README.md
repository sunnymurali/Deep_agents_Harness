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

## Security note
Local use only: there is no authentication, and uploaded files are stored under `data/`. Bind to 127.0.0.1.
SQL runs in a locked DuckDB (no file or network access). Never commit `.env`.
