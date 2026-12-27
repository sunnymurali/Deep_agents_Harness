"""The Deep Agents implementation from Langchain_deep_agents.ipynb, as a streaming service function.

Same agent: LangChain Deep Agents (`create_deep_agent`) with our own read-only tools bound to one ingested document,
the evidence check inside `give_answer` (a bad answer is sent back to the agent, up to MAX_REJECTS times), and the run
ending as soon as an answer is accepted. New here: two output modes (summary, structured) and a stream of events.
"""
import json
import logging
import re
import time
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from .evidence import as_text, check_evidence, schema_errors

MAX_REJECTS = 2            # give_answer may send an answer back this many times; after that it is recorded with its issues listed


class Evidence(BaseModel):
    claim: str                 # one fact, number or date from the answer
    unit: str                  # unit id such as "u012", or "sql" for a figure that came from a run_sql result
    quote: str                 # EXACT text from that unit (or from the run_sql result) that proves the claim on its own
    calculation: str = ""      # how a derived figure was computed (empty if the figure is quoted directly)


class RunState:
    """State of the one question being answered. Tools close over it, so concurrent questions never mix."""
    def __init__(self):
        self.read = set()      # unit ids the agent has read
        self.sql = []          # outputs of run_sql
        self.rejects = 0
        self.result = None


try:
    from langchain.agents.middleware import before_model

    @before_model(can_jump_to=["end"])
    def stop_after_answer(state, runtime):
        """End the run as soon as give_answer was accepted, so the model is not called once more just to repeat the answer."""
        last = state["messages"][-1]
        if isinstance(last, ToolMessage) and last.name == "give_answer" and str(last.content).startswith("recorded"):
            return {"jump_to": "end"}
    EXTRA_MIDDLEWARE = [stop_after_answer]
except Exception as e:                                           # pragma: no cover
    print("note: could not add the stop-after-answer step:", type(e).__name__)
    EXTRA_MIDDLEWARE = []


def _with_locations(doc, evidence):
    out = []
    for e in evidence:
        u = doc.index.get(e.get("unit"))
        out.append({**e, "location": u.label if u else ("SQL result" if str(e.get("unit", "")).lower() == "sql" else "?")})
    return out


def build_agent(doc, con, llm, mode, schema, state):
    """The agent for one question on one Document. `con` is a DuckDB cursor over the document's tables (or None)."""
    from deepagents import create_deep_agent

    @tool
    def search_doc(query: str) -> str:
        """Search the document. `query` is a regular expression or plain text, case-insensitive.
        Returns up to 15 matching units as '[id] location (k matches): ...snippet...'. Use read_unit to read one in full."""
        try:
            rx = re.compile(query, re.I)
        except re.error:
            rx = re.compile(re.escape(query), re.I)
        hits = []
        for u in doc.units:
            ms = list(rx.finditer(u.text))
            if ms:
                a = max(0, ms[0].start() - 80)
                b = min(len(u.text), ms[0].end() + 120)
                hits.append(f"[{u.id}] {u.label} ({len(ms)} matches): ..." + re.sub(r"\s+", " ", u.text[a:b]) + "...")
        if not hits:
            return "no matches. Try other words, a shorter pattern or synonyms."
        return f"{len(hits)} units match" + (" (showing the first 15)" if len(hits) > 15 else "") + ":\n" + "\n".join(hits[:15])

    @tool
    def read_unit(unit: str) -> str:
        """Return the full text of one unit, given its id such as 'u012'."""
        u = doc.index.get(unit.strip())
        if u is None:
            return f"ERROR: no unit '{unit}'. Ids look like u001 to u{len(doc.units):03d}."
        state.read.add(u.id)
        return f"[{u.id}] {u.label}\n{u.text}"

    @tool
    def outline() -> str:
        """List the units of the document in order: id, location and the first words. Use it to see how the document is laid out
        (for a long document only the first 150 units are listed; use search_doc to find the rest)."""
        lines = [f"[{u.id}] {u.label}: " + re.sub(r"\s+", " ", u.text[:70]) for u in doc.units[:150]]
        return f"{len(doc.units)} units" + (" (first 150 shown)" if len(doc.units) > 150 else "") + ":\n" + "\n".join(lines)

    @tool
    def describe_tables() -> str:
        """List the SQL tables made from the spreadsheet or CSV: table name, sheet, header row, columns with types, and 3 sample rows."""
        out = []
        for name, df in doc.tables.items():
            i = doc.table_info[name]
            out.append(f'table "{name}" (sheet "{i["sheet"]}", header at row {i["header_row"]}, {i["rows"]} rows' +
                       (f", rows {i['total_rows']} look like totals: exclude them with WHERE _row NOT IN (...)" if i["total_rows"] else "") + ")\n"
                       "columns: " + ", ".join(f'"{c}" {df[c].dtype}' for c in df.columns) + "\n" + df.head(3).to_string(index=False))
        return "\n\n".join(out)

    @tool
    def run_sql(sql: str) -> str:
        """Run ONE read-only SQL SELECT (or WITH ... SELECT) on the tables from describe_tables. Quote column names with double quotes.
        Column _row is the row number in the sheet. Returns up to 40 rows."""
        q = sql.strip().rstrip(";")
        if not re.match(r"(select|with)\b", q, re.I) or ";" in q:
            return "ERROR: only a single SELECT or WITH query is allowed."
        try:
            df = con.query_df(q)
        except Exception as e:
            return f"ERROR: {str(e)[:300]}"
        text = df.head(40).to_string(index=False) + f"\n({len(df)} rows" + (", first 40 shown)" if len(df) > 40 else ")")
        state.sql.append(text)
        return text

    def _record(answer_text, ev, reason, strict, extra_errors=()):
        """Check the evidence; reject (up to MAX_REJECTS times) or return the issues to record."""
        errs = list(extra_errors) + check_evidence(answer_text, ev, doc, read=state.read, sql_outputs=state.sql, strict=strict)
        if errs and state.rejects < MAX_REJECTS:
            state.rejects += 1
            return errs, f"REJECTED (attempt {state.rejects} of {MAX_REJECTS + 1}): " + " ".join(errs) + " Fix this and call give_answer again."
        return errs, None

    if mode == "structured":
        @tool
        def give_answer(result: Optional[dict], evidence: list[Evidence], reason: str = "") -> str:
            """Give the FINAL answer, once: `result` is a JSON object that follows the required schema exactly.
            `evidence` has one item for every fact, number and date in the result (claim, unit, quote, calculation).
            If the document does not contain what the schema asks for, use result null and a `reason`.
            The result and the evidence are checked in code; if rejected, fix what the message names and call this again."""
            if result is None:
                state.result = dict(mode=mode, result=None, valid=False, not_found=True, evidence=[], reason=reason, verified=False, issues=[])
                return "recorded"
            ev = [e if isinstance(e, dict) else e.model_dump() for e in evidence]
            serr = schema_errors(result, schema)
            errs, rejected = _record(as_text(result), ev, reason, True, extra_errors=[f"Schema: {s}" for s in serr])
            if rejected:
                return rejected
            state.result = dict(mode=mode, result=result, valid=not serr, not_found=False, evidence=_with_locations(doc, ev), reason=reason,
                                verified=not [x for x in errs if not x.startswith("Schema: ")], issues=errs)
            return "recorded" + (" (with issues)" if errs else "")
    else:
        @tool
        def give_answer(answer: str, evidence: Optional[list[Evidence]] = None, reason: str = "") -> str:
            """Give the FINAL answer, once: a thorough, verbose answer in Markdown.
            `evidence` (optional but encouraged) lists quotes for the key facts and figures (claim, unit, quote, calculation).
            If the document does not say, use answer NOT_FOUND and a `reason` (what you searched, where you looked).
            Quotes you give are checked in code; if one is rejected, fix it and call this again."""
            ev = [e if isinstance(e, dict) else e.model_dump() for e in (evidence or [])]
            if answer.strip().upper() == "NOT_FOUND":
                state.result = dict(mode=mode, answer="NOT_FOUND", evidence=[], reason=reason, verified=False, issues=[])
                return "recorded"
            errs, rejected = _record(answer, ev, reason, False)
            if rejected:
                return rejected
            state.result = dict(mode=mode, answer=answer, evidence=_with_locations(doc, ev), reason=reason, verified=not errs, issues=errs)
            return "recorded" + (" (with issues)" if errs else "")

    sql_tools = bool(con)
    head = f"""You answer questions about ONE document ({doc.kind}, {len(doc.units)} units) using the tools search_doc, read_unit, outline{', describe_tables, run_sql' if sql_tools else ''} and give_answer.
The document is split into units. Each unit has an id such as u012 and a location (a page, a section and paragraphs, lines, or a sheet and rows).
Search first, read only the units you need. Answer ONLY from the document; do not use outside knowledge. Do arithmetic carefully and show the sums.
"""
    sql_part = """The tables of the file are loaded for SQL. Call describe_tables first, then use run_sql for counts, sums, averages, rankings and filters;
do not add up rows yourself. Leave out rows listed as totals. To cite a figure that came from a query, use unit "sql" and quote the exact text
of the run_sql result. Use search_doc and read_unit for titles, notes and anything that is text.
""" if sql_tools else ""
    if mode == "structured":
        tail = f"""OUTPUT MODE: structured. The final answer is a JSON object that must follow this JSON Schema exactly (field names, types, required fields, enums):
{json.dumps(schema, indent=1)}
When done, call give_answer ONCE with:
- result: the JSON object. Fill every field from the document. Use null for a value only if the schema allows null.
- evidence: one item for EVERY fact, number and date in the result. Each item: claim, unit, quote (EXACT text that proves the claim on its own,
  including the row or column label for table figures) and calculation (how a derived figure was computed, otherwise empty).
  Read a unit with read_unit before you cite it.
- reason: why, only if you use result null.
If the document does not contain what the schema asks for, call give_answer with result null and a reason.
If give_answer replies REJECTED, fix what it names and call it again."""
    else:
        tail = """OUTPUT MODE: summary. Write a thorough, verbose answer in Markdown: cover every relevant point, with short headings and bullet lists where they help,
and give key figures together with their context (period, unit, what they refer to). For a broad question read many units (use outline and search_doc
to cover the document), not just the first match.
When done, call give_answer ONCE with:
- answer: the verbose Markdown answer
- evidence: optional but encouraged: items (claim, unit, quote, calculation) for the key facts and figures. Quotes must be EXACT.
- reason: only for NOT_FOUND, what you searched and where you looked.
If the document does not say, call give_answer with answer NOT_FOUND and a reason.
If give_answer replies REJECTED, fix what it names and call it again."""
    system = head + sql_part + tail + "\nDo not use the file tools; the document is not in the file system."

    tools = [search_doc, read_unit, outline] + ([describe_tables, run_sql] if sql_tools else []) + [give_answer]
    return create_deep_agent(model=llm, tools=tools, system_prompt=system, middleware=EXTRA_MIDDLEWARE)   # default backend: in-memory, no shell


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") in (None, "text", "output_text"))
    return ""


def _clip(obj, n=1500):
    """JSON-safe copy of obj with long strings shortened (for the event stream)."""
    if isinstance(obj, str):
        return obj if len(obj) <= n else obj[:n] + f"... [{len(obj) - n} more characters]"
    if isinstance(obj, dict):
        return {k: _clip(v, n) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clip(v, n) for v in obj]
    return obj if isinstance(obj, (int, float, bool)) or obj is None else str(obj)


def run_question(*, doc, con, llm, settings, tracing, question, mode, schema, emit, cancelled, session_id=None, max_steps=None):
    """Answer one question. Calls emit(type, **data) for every step (model call, tool call, tool result, answer, error, done).
    Never raises: failures become an `error` event."""
    state = RunState()
    t0 = time.time()
    totals = {"in": 0, "out": 0, "model_calls": 0, "tool_calls": 0}
    started, last_text = {}, [""]
    limit = max_steps or (120 if mode == "summary" else 60)

    def body():
        agent = build_agent(doc, con, llm, mode, schema, state)
        attrs = dict(tags=["deepagents", "doc-qa", mode], session_id=session_id,
                     metadata={"model": settings.model, "file": doc.path.replace("\\", "/").rsplit("/", 1)[-1], "kind": doc.kind,
                               "units": str(len(doc.units)), "mode": mode, "framework": "deepagents"})
        if not session_id:
            attrs.pop("session_id")
        with tracing.attrs(**attrs):
            tracing.set_input({"question": question, "mode": mode})
            cfg = {"recursion_limit": limit}                       # loop protection: stops a runaway agent
            h = tracing.handler()
            if h:
                cfg["callbacks"] = [h]
            tid = tracing.trace_id()
            if tid:
                emit("trace", trace_id=tid)
            seen = set()
            for chunk in agent.stream({"messages": [{"role": "user", "content": question}]}, config=cfg, stream_mode="updates"):
                if cancelled():
                    return
                for _node, upd in chunk.items():
                    msgs = upd.get("messages") if isinstance(upd, dict) else None
                    if msgs is None:
                        continue
                    msgs = getattr(msgs, "value", msgs)               # a state overwrite wraps the list
                    for m in (msgs if isinstance(msgs, list) else [msgs]):
                        key = (type(m).__name__, getattr(m, "id", None) or id(m), getattr(m, "tool_call_id", None))
                        if key in seen or isinstance(m, HumanMessage):
                            continue
                        seen.add(key)
                        if isinstance(m, AIMessage):
                            um = m.usage_metadata or {}
                            totals["in"] += um.get("input_tokens", 0)
                            totals["out"] += um.get("output_tokens", 0)
                            totals["model_calls"] += 1
                            text = _text(m.content).strip()
                            if text:
                                last_text[0] = text
                            emit("model", step=totals["model_calls"], input_tokens=um.get("input_tokens", 0), output_tokens=um.get("output_tokens", 0),
                                 text=text[:1500], tool_calls=len(m.tool_calls))
                            for c in m.tool_calls:
                                totals["tool_calls"] += 1
                                started[c["id"]] = time.time()
                                emit("tool_call", id=c["id"], name=c["name"], args=_clip(c["args"]))
                        elif isinstance(m, ToolMessage):
                            out = _text(m.content) if not isinstance(m.content, str) else m.content
                            ms = round((time.time() - started.get(m.tool_call_id, time.time())) * 1000)
                            emit("tool_result", id=m.tool_call_id, name=m.name, output=_clip(out, 3000), chars=len(out), ms=ms,
                                 rejected=out.startswith("REJECTED"), error=out.startswith("ERROR"))
            return True

    try:
        emit("start", mode=mode, document=doc.path.replace("\\", "/").rsplit("/", 1)[-1], units=len(doc.units), tables=list(doc.tables))
        finished = tracing.wrap("doc_qa_deepagents", body)()
        if finished is None and cancelled():
            return
        res = state.result
        if res is None and mode == "summary" and last_text[0]:      # the model wrote an answer but did not call give_answer
            res = dict(mode=mode, answer=last_text[0], evidence=[], reason="", verified=False,
                       issues=["The agent did not call give_answer; this is its last message, with no evidence check."])
        if res is None:
            raise RuntimeError("the agent finished without a recorded answer")
        stats = dict(seconds=round(time.time() - t0, 1), model_calls=totals["model_calls"], tool_calls=totals["tool_calls"], rejections=state.rejects,
                     input_tokens=totals["in"], output_tokens=totals["out"], cost_usd=settings.cost(totals["in"], totals["out"]))
        if res.get("answer") != "NOT_FOUND" and not res.get("not_found"):
            tracing.score("evidence_verified", 1.0 if res["verified"] else 0.0, "; ".join(res["issues"]) or "all evidence checked")
        emit("answer", **res)
        emit("done", **stats)
    except Exception as e:
        name = type(e).__name__
        logging.getLogger("app.agent").exception("run failed (%s)", name)          # full traceback goes to the log, a short message to the UI
        msg = (f"The agent hit its step limit ({limit}) before answering." if name == "GraphRecursionError" else f"{name}: {str(e)[:400]}")
        emit("error", message=msg)
        emit("done", seconds=round(time.time() - t0, 1), model_calls=totals["model_calls"], tool_calls=totals["tool_calls"], rejections=state.rejects,
             input_tokens=totals["in"], output_tokens=totals["out"], cost_usd=settings.cost(totals["in"], totals["out"]))
    finally:
        tracing.flush()
