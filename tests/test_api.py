"""API tests with a scripted model: the real Deep Agents graph and the real tools run; only the language model is faked (no tokens)."""
import io

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage

from app.config import Settings
from app.main import create_app
from app.tracing import Tracing
from conftest import parse_sse
from fakes import ScriptedModel, call

SCHEMA = {"type": "object", "properties": {"supplier": {"type": "string"}, "share_percent": {"type": "number"}}, "required": ["supplier", "share_percent"]}
EV = [{"claim": "Acme supplies 40%", "unit": "u001", "quote": "Acme | 40%", "calculation": ""}]


def make_client(tmp_path, steps=None, **kw):
    settings = Settings(data_dir=tmp_path / "data", base_url="x", api_key="y", **kw)
    app = create_app(settings, llm_factory=(lambda: ScriptedModel(steps=steps)) if steps else None, tracing=Tracing())
    return TestClient(app)


def upload(c, path):
    r = c.post("/api/documents", files={"file": (path.name, path.read_bytes())})
    assert r.status_code == 201, r.text
    return r.json()


def ask(c, doc_id, **body):
    r = c.post(f"/api/documents/{doc_id}/ask", json=body)
    assert r.status_code == 200, r.text
    return parse_sse(r.text)


def types(events):
    return [e["type"] for e in events]


def test_summary_streams_tool_calls_and_stops_after_answer(tmp_path, docx_path):
    c = make_client(tmp_path, [call("search_doc", query="Acme"), call("read_unit", unit="u001"),
                               call("give_answer", answer="## Suppliers\nAcme supplies **40%** of the supply.", evidence=EV)])
    info = upload(c, docx_path)
    ev = ask(c, info["id"], question="Who supplies the most?", mode="summary")
    t = types(ev)
    assert t[0] == "start" and t[-2:] == ["answer", "done"]
    assert [e["name"] for e in ev if e["type"] == "tool_call"] == ["search_doc", "read_unit", "give_answer"]
    assert all(e["type"] != "error" for e in ev)
    ans = next(e for e in ev if e["type"] == "answer")
    assert ans["mode"] == "summary" and ans["verified"] and ans["evidence"][0]["location"].startswith("section")
    done = ev[-1]
    assert done["model_calls"] == 3 and done["tool_calls"] == 3 and done["rejections"] == 0     # no extra model call after the answer
    assert done["input_tokens"] > 0 and done["cost_usd"] > 0
    results = [e for e in ev if e["type"] == "tool_result"]
    assert len(results) == 3 and "Acme | 40%" in results[1]["output"]


def test_structured_rejects_schema_violation_then_accepts(tmp_path, docx_path):
    c = make_client(tmp_path, [call("read_unit", unit="u001"),
                               call("give_answer", result={"supplier": "Acme"}, evidence=EV),                        # share_percent missing
                               call("give_answer", result={"supplier": "Acme", "share_percent": 40}, evidence=EV)])
    info = upload(c, docx_path)
    ev = ask(c, info["id"], question="Top supplier and share?", mode="structured", output_schema=SCHEMA)
    rejected = [e for e in ev if e["type"] == "tool_result" and e["rejected"]]
    assert len(rejected) == 1 and "share_percent" in rejected[0]["output"]
    ans = next(e for e in ev if e["type"] == "answer")
    assert ans["result"] == {"supplier": "Acme", "share_percent": 40} and ans["valid"] and ans["verified"]
    assert ev[-1]["rejections"] == 1


def test_structured_gives_up_after_two_rejections_and_reports_issues(tmp_path, docx_path):
    bad = call("give_answer", result={"supplier": "Acme", "share_percent": 40}, evidence=[{**EV[0], "quote": "made up"}])
    c = make_client(tmp_path, [call("read_unit", unit="u001"), bad, bad, bad, bad])
    info = upload(c, docx_path)
    ev = ask(c, info["id"], question="q", mode="structured", output_schema=SCHEMA)
    ans = next(e for e in ev if e["type"] == "answer")
    assert ans["verified"] is False and ans["issues"] and ev[-1]["rejections"] == 2


def test_not_found(tmp_path, docx_path):
    c = make_client(tmp_path, [call("search_doc", query="CEO"), call("give_answer", answer="NOT_FOUND", reason="searched CEO, no matches")])
    ev = ask(c, upload(c, docx_path)["id"], question="Who is the CEO?", mode="summary")
    ans = next(e for e in ev if e["type"] == "answer")
    assert ans["answer"] == "NOT_FOUND" and "CEO" in ans["reason"]


def test_spreadsheet_sql_tools_and_sql_evidence(tmp_path, xlsx_path):
    def cite(messages):                     # quote the number that run_sql returned
        out = next(m.content for m in reversed(messages) if isinstance(m, ToolMessage) and m.name == "run_sql")
        assert "465232.5" in out
        return call("give_answer", answer="Total revenue is 465,232.5 (the total row is excluded).",
                    evidence=[{"claim": "total revenue", "unit": "sql", "quote": "465232.5", "calculation": "SUM(Revenue) without row 34"}])(messages)

    c = make_client(tmp_path, [call("describe_tables"), call("run_sql", sql='SELECT SUM("Revenue") AS total FROM sales_2025 WHERE _row <> 34'), cite])
    info = upload(c, xlsx_path)
    assert info["tables"][0]["name"] == "sales_2025" and info["warnings"]
    ev = ask(c, info["id"], question="Total revenue?", mode="summary")
    assert next(e for e in ev if e["type"] == "answer")["verified"] is True


def test_sql_is_read_only_and_cannot_touch_files(tmp_path, xlsx_path):
    steps = [call("run_sql", sql="DROP TABLE sales_2025"), call("run_sql", sql="SELECT * FROM read_csv('x.csv')"),
             call("run_sql", sql="SELECT 1; SELECT 2"), call("give_answer", answer="NOT_FOUND", reason="r")]
    c = make_client(tmp_path, steps)
    ev = ask(c, upload(c, xlsx_path)["id"], question="q", mode="summary")
    outs = [e["output"] for e in ev if e["type"] == "tool_result" and e["name"] == "run_sql"]
    assert len(outs) == 3 and all(o.startswith("ERROR") for o in outs)


def test_summary_without_give_answer_falls_back_to_last_message(tmp_path, docx_path):
    from langchain_core.messages import AIMessage
    c = make_client(tmp_path, [lambda m: AIMessage(content="Plain answer without the tool.")])
    ev = ask(c, upload(c, docx_path)["id"], question="q", mode="summary")
    ans = next(e for e in ev if e["type"] == "answer")
    assert ans["answer"].startswith("Plain answer") and ans["verified"] is False and ans["issues"]


def test_endpoints_and_errors(tmp_path, docx_path):
    c = make_client(tmp_path, [call("give_answer", answer="NOT_FOUND", reason="r")])
    assert c.get("/api/health").json()["model_configured"] is True
    assert c.get("/").status_code == 200 and "deep_agents_research" in c.get("/").text
    r = c.post("/api/documents", files={"file": ("x.png", b"x")})
    assert r.status_code == 415
    r = c.post("/api/documents", files={"file": ("bad.docx", b"not a docx")})
    assert r.status_code == 422
    info = upload(c, docx_path)
    assert [d["id"] for d in c.get("/api/documents").json()] == [info["id"]]
    assert c.get(f"/api/documents/{info['id']}").json()["unit_list"]
    assert c.get("/api/documents/nope").status_code == 404
    url = f"/api/documents/{info['id']}/ask"
    assert c.post(url, json={"question": "q", "mode": "structured"}).status_code == 422                    # schema missing
    assert c.post(url, json={"question": "q", "mode": "structured", "output_schema": {"type": "nonsense"}}).status_code == 422
    assert c.post(url, json={"question": "", "mode": "summary"}).status_code == 422
    assert c.post(url, json={"question": "q", "mode": "other"}).status_code == 422
    assert c.post("/api/documents/nope/ask", json={"question": "q"}).status_code == 404
    assert c.delete(f"/api/documents/{info['id']}").status_code == 204
    assert c.delete(f"/api/documents/{info['id']}").status_code == 404
    assert not (tmp_path / "data" / "uploads" / info["id"]).exists()


def test_upload_size_limit_and_filename_is_sanitized(tmp_path, docx_path):
    c = make_client(tmp_path, None, max_upload_mb=0)
    r = c.post("/api/documents", files={"file": ("a.txt", b"hello")})
    assert r.status_code == 413
    assert list((tmp_path / "data" / "uploads").iterdir()) == []                      # nothing left behind
    c = make_client(tmp_path / "two", None)
    r = c.post("/api/documents", files={"file": ("../../evil name.txt", b"hello there, this is a text file with enough text to be a unit")})
    assert r.status_code == 201 and r.json()["name"] == "evil name.txt"


def test_model_not_configured_gives_503(tmp_path, docx_path):
    c = make_client(tmp_path, None)
    c.app.state  # noqa
    settings = Settings(data_dir=tmp_path / "data2")                                    # no base_url, no key
    c = TestClient(create_app(settings, tracing=Tracing()))
    info = upload(c, docx_path)
    assert c.post(f"/api/documents/{info['id']}/ask", json={"question": "q"}).status_code == 503


def test_log_file_records_upload_and_every_step(tmp_path, docx_path):
    from conftest import LOG_FILE
    c = make_client(tmp_path, [call("search_doc", query="Acme"), call("give_answer", answer="NOT_FOUND", reason="r")])
    info = upload(c, docx_path)
    ev = ask(c, info["id"], question="Who is the CEO of Zorblax?", mode="summary")
    for h in __import__("logging").getLogger("app").handlers:
        h.flush()
    text = LOG_FILE.read_text(encoding="utf-8")
    rid = next(l for l in text.splitlines() if "Zorblax" in l).split("[")[1].split("]")[0]
    mine = [l for l in text.splitlines() if f"[{rid}]" in l]
    joined = "\n".join(mine)
    for needle in ("ask doc=", "start mode=summary", "model call #1", "tool call search_doc", "tool result search_doc", "tool call give_answer", "answer mode=summary", "done in"):
        assert needle in joined, needle
    assert f"upload ok: id={info['id']}" in text and "kind=docx" in text
    assert "api_key" not in text.lower()


def test_documents_survive_restart(tmp_path, docx_path):
    c = make_client(tmp_path, None)
    info = upload(c, docx_path)
    with make_client(tmp_path, None) as c2:                                             # a new app on the same data folder
        assert [d["id"] for d in c2.get("/api/documents").json()] == [info["id"]]
