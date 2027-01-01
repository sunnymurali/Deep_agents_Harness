"""The API and the chat UI.

Endpoints
  GET    /api/health                      status: model configured? Langfuse on? documents loaded?
  POST   /api/documents                   upload one file (multipart field "file"): parsed immediately, returns its info
  GET    /api/documents                   list uploaded documents
  GET    /api/documents/{id}              one document: units, tables, warnings
  DELETE /api/documents/{id}              forget the document and delete its file
  POST   /api/documents/{id}/ask          ask a question: streams Server-Sent Events (tool calls, results, the answer)
The UI is served from /.
"""
import json
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import run_question
from .config import Settings
from .evidence import check_schema
import logging
import uuid

from .ingest import SUPPORTED_EXTENSIONS
from .logs import clip, setup_logging
from .store import DocStore, Entry
from .tracing import Tracing
from .viewer import add_viewer_routes

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("app.api")


def log_event(rid: str, ev: dict) -> None:
    """One log line per agent event. INFO: what happened. DEBUG: full tool output and model text."""
    t, ty = ev.get("t"), ev["type"]
    if ty == "start":
        log.info("[%s] start mode=%s doc=%s units=%s tables=%s", rid, ev["mode"], ev["document"], ev["units"], ev["tables"])
    elif ty == "trace":
        log.info("[%s] langfuse trace %s", rid, ev["trace_id"])
    elif ty == "model":
        log.info("[%s] +%.1fs model call #%s: %s in / %s out tokens, %s tool call(s)", rid, t, ev["step"], ev["input_tokens"], ev["output_tokens"], ev["tool_calls"])
        if ev.get("text"):
            log.debug("[%s] model text: %s", rid, clip(ev["text"], 1500))
    elif ty == "tool_call":
        log.info("[%s] +%.1fs tool call %s %s", rid, t, ev["name"], clip(ev["args"], 400))
    elif ty == "tool_result":
        lvl = logging.WARNING if (ev["rejected"] or ev["error"]) else logging.INFO
        flag = " REJECTED" if ev["rejected"] else " ERROR" if ev["error"] else ""
        log.log(lvl, "[%s] +%.1fs tool result %s%s %sms %s chars: %s", rid, t, ev["name"], flag, ev["ms"], ev["chars"], clip(ev["output"], 300 if lvl == logging.WARNING else 120))
        log.debug("[%s] tool output %s: %s", rid, ev["name"], clip(ev["output"], 3000))
    elif ty == "answer":
        shown = ev.get("result") if ev.get("mode") == "structured" else ev.get("answer")
        log.info("[%s] answer mode=%s verified=%s valid=%s evidence=%d issues=%s: %s", rid, ev.get("mode"), ev.get("verified"), ev.get("valid"),
                 len(ev.get("evidence") or []), ev.get("issues") or [], clip(shown, 300))
    elif ty == "error":
        log.error("[%s] error: %s", rid, ev["message"])
    elif ty == "done":
        log.info("[%s] done in %ss: %s model calls, %s tool calls, %s rejections, %s in / %s out tokens, ~$%.3f", rid, ev.get("seconds"), ev.get("model_calls"),
                 ev.get("tool_calls"), ev.get("rejections"), ev.get("input_tokens"), ev.get("output_tokens"), ev.get("cost_usd") or 0)


class NoCacheStatic(StaticFiles):
    """Serve the UI with `Cache-Control: no-cache` so an edited page or script is never shown stale."""
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["summary", "structured"] = "summary"      # summary: verbose answer; structured: a JSON object that follows output_schema
    output_schema: Optional[dict] = None                    # JSON Schema, required when mode is "structured"
    max_steps: Optional[int] = Field(default=None, ge=5, le=300)


def doc_info(e: Entry, detail: bool = False) -> dict:
    d = e.doc
    info = {
        "id": e.id, "name": e.name, "kind": d.kind, "size_bytes": e.size, "uploaded_at": e.uploaded_at,
        "units": len(d.units), "characters": sum(len(u.text) for u in d.units), "engine": d.engine,
        "tables": [{"name": n, "rows": len(t), "columns": [str(c) for c in t.columns[1:]]} for n, t in d.tables.items()],
        "warnings": d.warnings,
    }
    if detail:
        info["unit_list"] = [{"id": u.id, "label": u.label, "page": u.page, "preview": u.text[:100]} for u in d.units[:200]]
    return info


def create_app(settings: Settings | None = None, llm_factory=None, tracing: Tracing | None = None, engine="from-settings") -> FastAPI:
    """engine: an OCR / layout engine object (tests pass a fake one), None for local parsers only, or leave it to build one from settings."""
    settings = settings or Settings.from_env()
    setup_logging()
    tracing = tracing or Tracing()
    if isinstance(engine, str):
        engine = settings.make_engine()
    store = DocStore(settings.data_dir, settings.max_upload_mb, engine=engine, ocr_mode=settings.ocr_mode)
    log.info("ocr: engine=%s mode=%s", engine.name if engine else "none (local parsers only)", settings.ocr_mode)
    llm_box = {}
    log.info("config: model=%s model_configured=%s langfuse=%s data_dir=%s max_upload_mb=%s", settings.model,
             bool(llm_factory or (settings.base_url and settings.api_key)), tracing.enabled, settings.data_dir, settings.max_upload_mb)

    def get_llm():
        if "llm" not in llm_box:
            llm_box["llm"] = (llm_factory or settings.make_llm)()
        return llm_box["llm"]

    @asynccontextmanager
    async def lifespan(_app):
        n = store.load_existing()
        log.info("startup: reloaded %d document(s) from %s", n, store.root)
        yield
        log.info("shutdown")

    app = FastAPI(title="deep_agents_research", lifespan=lifespan)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "model": settings.model, "model_configured": bool(llm_factory or (settings.base_url and settings.api_key)),
                "langfuse": tracing.enabled, "documents": len(store.list()), "supported_extensions": SUPPORTED_EXTENSIONS,
                "max_upload_mb": settings.max_upload_mb, "ocr_engine": engine.name if engine else None, "ocr_mode": settings.ocr_mode}

    @app.post("/api/documents", status_code=201)
    def upload(file: UploadFile = File(...)):
        name = file.filename or "upload"
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            log.warning("upload rejected: %r has unsupported type %r", name, ext)
            raise HTTPException(415, f"unsupported file type {ext!r}; supported: {SUPPORTED_EXTENSIONS}")
        t0 = time.time()
        log.info("upload started: %r", name)
        try:
            entry = store.add(name, file.file.read)
        except OverflowError as e:
            log.warning("upload rejected: %r: %s", name, e)
            raise HTTPException(413, str(e))
        except ValueError as e:
            log.warning("upload rejected: %r: %s", name, e)
            raise HTTPException(422, str(e))
        except Exception as e:
            log.exception("upload failed: %r", name)
            raise HTTPException(422, f"could not read this file: {type(e).__name__}: {str(e)[:200]}")
        d = entry.doc
        log.info("upload ok: id=%s name=%r kind=%s engine=%s size=%.1f MB units=%d chars=%d tables=%s parsed in %.1fs", entry.id, entry.name,
                 d.kind, d.engine, entry.size / 1048576, len(d.units), sum(len(u.text) for u in d.units), list(d.tables), time.time() - t0)
        for w in d.warnings:
            log.warning("upload %s warning: %s", entry.id, clip(w, 300))
        return doc_info(entry, detail=True)

    @app.get("/api/documents")
    def list_documents():
        return [doc_info(e) for e in store.list()]

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: str):
        e = store.get(doc_id)
        if not e:
            raise HTTPException(404, "no such document")
        return doc_info(e, detail=True)

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str):
        if not store.delete(doc_id):
            log.warning("delete: no such document %s", doc_id)
            raise HTTPException(404, "no such document")
        viewer.forget(doc_id)
        log.info("deleted document %s", doc_id)

    @app.post("/api/documents/{doc_id}/ask")
    def ask(doc_id: str, req: AskRequest):
        entry = store.get(doc_id)
        if not entry:
            raise HTTPException(404, "no such document")
        if req.mode == "structured":
            if not req.output_schema:
                raise HTTPException(422, "mode 'structured' needs output_schema (a JSON Schema)")
            try:
                check_schema(req.output_schema)
            except ValueError as e:
                raise HTTPException(422, str(e))
        try:
            llm = get_llm()
        except RuntimeError as e:
            raise HTTPException(503, str(e))

        q: queue.Queue = queue.Queue()
        cancel = threading.Event()
        finished = threading.Event()
        t0 = time.time()
        rid = uuid.uuid4().hex[:8]
        log.info("[%s] ask doc=%s (%s) mode=%s question=%r schema_keys=%s", rid, entry.id, entry.name, req.mode, clip(req.question, 300),
                 list((req.output_schema or {}).get("properties", {}))[:12] or None)

        def emit(type_, **data):
            ev = {"type": type_, "t": round(time.time() - t0, 2), **data}
            try:
                log_event(rid, ev)
            except Exception:
                log.exception("[%s] could not log an event", rid)
            q.put(ev)

        def worker():
            try:
                run_question(doc=entry.doc, con=entry.sql, llm=llm, settings=settings, tracing=tracing, question=req.question, mode=req.mode,
                             schema=req.output_schema, emit=emit, cancelled=cancel.is_set, session_id=entry.id, max_steps=req.max_steps)
            except Exception as e:                                    # run_question reports its own errors; this is the last resort
                log.exception("[%s] worker crashed", rid)
                emit("error", message=f"{type(e).__name__}: {str(e)[:300]}")
                emit("done")
            finally:
                q.put(None)

        threading.Thread(target=worker, daemon=True).start()

        def events():
            try:
                while True:
                    try:
                        item = q.get(timeout=15)
                    except queue.Empty:
                        yield ": keep-alive\n\n"
                        continue
                    if item is None:
                        finished.set()
                        break
                    yield f"data: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"
            finally:
                if not finished.is_set():
                    log.warning("[%s] client disconnected after %.1fs: cancelling the run", rid, time.time() - t0)
                cancel.set()                                              # the browser went away: stop the agent

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    viewer = add_viewer_routes(app, store, engine)                 # document viewer + evidence highlighting (app/viewer.py)

    app.mount("/", NoCacheStatic(directory=STATIC, html=True), name="ui")
    return app


_app = None


def __getattr__(name):                  # `uvicorn app.main:app` builds the app on first access (so importing this module has no side effects)
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
