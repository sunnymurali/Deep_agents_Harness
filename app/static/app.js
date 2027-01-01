"use strict";
// deep_agents_research UI: upload a document, pick Summary or Structured, ask, and watch every step of the agent.

const $ = (sel, root = document) => root.querySelector(sel);

function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid != null) e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return e;
}

const PRESETS = {
  "Key facts": { type: "object", properties: { title: { type: "string" }, main_topic: { type: "string" },
    key_figures: { type: "array", items: { type: "object", properties: { name: { type: "string" }, value: { type: "string" }, context: { type: "string" } }, required: ["name", "value"] } } },
    required: ["title", "key_figures"] },
  "List of items with amounts": { type: "object", properties: { items: { type: "array", items: { type: "object",
    properties: { name: { type: "string" }, amount: { type: ["number", "null"] }, note: { type: "string" } }, required: ["name", "amount"] } },
    total: { type: ["number", "null"] } }, required: ["items"] },
  "Yes / no with reason": { type: "object", properties: { answer: { type: "string", enum: ["yes", "no", "unclear"] }, reason: { type: "string" } }, required: ["answer", "reason"] },
};

const state = { docs: [], docId: null, busy: false, ctrl: null, chats: {} };

// ---------------------------------------------------------------- helpers
async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(detail);
  }
  return res.status === 204 ? null : res.json();
}
const fmtBytes = n => n > 1048576 ? (n / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(n / 1024)) + " KB";
const short = (v, n = 60) => { const s = typeof v === "string" ? v : JSON.stringify(v); return s.length > n ? s.slice(0, n) + "…" : s; };
const argSummary = args => Object.entries(args || {}).map(([k, v]) => `${k}=${short(v)}`).join(", ");
const secs = t => (t ?? 0).toFixed(1) + "s";

// A small, safe Markdown renderer (headings, lists, bold, italics, code, tables). Everything is escaped first.
function md(src) {
  const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = s => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*\w])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  const lines = src.replace(/\r/g, "").split("\n"); let out = "", i = 0, list = null;
  const closeList = () => { if (list) { out += `</${list}>`; list = null; } };
  const cells = l => l.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
  while (i < lines.length) {
    const l = lines[i];
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(lines[i + 1])) {
      closeList(); const head = cells(l); i += 2; let rows = "";
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) { rows += "<tr>" + cells(lines[i]).map(c => `<td>${inline(c)}</td>`).join("") + "</tr>"; i++; }
      out += `<table><thead><tr>${head.map(c => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>`; continue;
    }
    let m;
    if ((m = l.match(/^(#{1,4})\s+(.*)$/))) { closeList(); const n = Math.min(m[1].length + 1, 4); out += `<h${n}>${inline(m[2])}</h${n}>`; }
    else if ((m = l.match(/^\s*[-*•]\s+(.*)$/))) { if (list !== "ul") { closeList(); out += "<ul>"; list = "ul"; } out += `<li>${inline(m[1])}</li>`; }
    else if ((m = l.match(/^\s*\d+[.)]\s+(.*)$/))) { if (list !== "ol") { closeList(); out += "<ol>"; list = "ol"; } out += `<li>${inline(m[1])}</li>`; }
    else if (!l.trim()) closeList();
    else { closeList(); out += `<p>${inline(l)}</p>`; }
    i++;
  }
  closeList(); return out;
}

// ---------------------------------------------------------------- documents
async function refreshDocs(selectId) {
  state.docs = await api("/api/documents");
  if (selectId) state.docId = selectId;
  if (state.docId && !state.docs.some(d => d.id === state.docId)) state.docId = null;
  if (!state.docId && state.docs.length) state.docId = state.docs[0].id;
  renderDocs(); showChat();
}

function renderDocs() {
  const ul = $("#docs"); ul.replaceChildren();
  for (const d of state.docs) {
    ul.append(h("li", { class: d.id === state.docId ? "sel" : "", onclick: () => { state.docId = d.id; renderDocs(); showChat(); } },
      h("span", { class: "badge", text: d.kind }), h("span", { class: "name", title: d.name, text: d.name }),
      h("button", { title: "Remove this document", "aria-label": "Remove " + d.name, onclick: async ev => {
        ev.stopPropagation(); if (!confirm(`Remove ${d.name}?`)) return;
        await api(`/api/documents/${d.id}`, { method: "DELETE" }); delete state.chats[d.id]; refreshDocs();
      } }, "×")));
  }
  const d = state.docs.find(x => x.id === state.docId), box = $("#docinfo"); box.replaceChildren();
  if (!d) return;
  box.append(h("div", { text: `${d.kind.toUpperCase()}, ${fmtBytes(d.size_bytes)}, ${d.units} units, ${d.characters.toLocaleString()} characters` }));
  if (d.tables.length) box.append(h("ul", {}, d.tables.map(t => h("li", { text: `table ${t.name}: ${t.rows} rows, ${t.columns.slice(0, 6).join(", ")}${t.columns.length > 6 ? ", …" : ""}` }))));
  for (const w of d.warnings) box.append(h("div", { class: "w", text: "⚠ " + w }));
  box.append(h("button", { class: "linkbtn", type: "button", onclick: () => openViewer(d.id) }, "View document"));
}

async function upload(file) {
  const status = $("#upload-status"); status.className = "muted small"; status.textContent = `Uploading and parsing ${file.name}…`;
  const fd = new FormData(); fd.append("file", file);
  try {
    const info = await api("/api/documents", { method: "POST", body: fd });
    status.textContent = `Ready: ${info.name}`; await refreshDocs(info.id);
  } catch (e) { status.className = "error small"; status.textContent = e.message; }
}

// ---------------------------------------------------------------- mode and schema
const mode = () => $("input[name=mode]:checked").value;
function initMode() {
  const sel = $("#preset");
  for (const name of Object.keys(PRESETS)) sel.append(h("option", { value: name, text: name }));
  sel.append(h("option", { value: "", text: "Custom" }));
  const apply = () => { if (sel.value) $("#schema").value = JSON.stringify(PRESETS[sel.value], null, 2); };
  sel.addEventListener("change", apply); apply();
  $("#schema").addEventListener("input", () => { sel.value = ""; $("#schema-error").textContent = ""; });
  for (const r of document.querySelectorAll("input[name=mode]")) r.addEventListener("change", () => {
    const s = mode() === "structured"; $("#schema-box").hidden = !s;
    $("#mode-help").textContent = s ? "Structured: the answer is a JSON object that must follow the schema. A result that does not validate is sent back to the agent." : "Summary: a thorough, verbose answer in prose.";
  });
}

// ---------------------------------------------------------------- chat
function showChat() {
  const box = $("#messages"); box.replaceChildren();
  const has = !!state.docId;
  $("#empty").hidden = has; box.hidden = !has;
  $("#question").disabled = !has || state.busy; $("#send").disabled = !has || state.busy;
  if (has) {
    if (!state.chats[state.docId]) state.chats[state.docId] = [];
    box.append(...state.chats[state.docId]);                          // restore this document's conversation
    scrollDown();
  }
}
function scrollDown() { const m = $("#messages"); m.scrollTop = m.scrollHeight; }
function threadAdd(...nodes) { state.chats[state.docId].push(...nodes); $("#messages").append(...nodes); scrollDown(); }

function stepRow(cls, time, what) { return h("div", { class: "step " + cls }, h("div", { class: "line" }, h("span", { class: "t", text: time }), h("span", { class: "what" }, what))); }

function renderAnswer(box, a) {
  const notFound = a.answer === "NOT_FOUND" || a.not_found;
  const head = h("div", { class: "answer-head" });
  const badge = notFound ? h("span", { class: "badge warn", text: "not found in the document" })
    : a.verified ? h("span", { class: "badge ok", text: "evidence verified" }) : h("span", { class: "badge warn", text: "evidence issues" });
  head.append(badge);
  if (a.mode === "structured" && !notFound) head.append(h("span", { class: "badge " + (a.valid ? "ok" : "bad"), text: a.valid ? "valid against the schema" : "does not match the schema" }));
  head.append(h("span", { class: "spacer" }));
  box.append(head);
  if (notFound) {
    box.append(h("p", { text: "The document does not contain this." }));
    if (a.reason) box.append(h("p", { class: "muted", text: "Where the agent looked: " + a.reason }));
  } else if (a.mode === "structured") {
    const text = JSON.stringify(a.result, null, 2);
    head.append(h("button", { class: "linkbtn", type: "button", onclick: async ev => { await navigator.clipboard.writeText(text); ev.target.textContent = "Copied"; } }, "Copy JSON"));
    box.append(h("pre", { class: "json", text }));
  } else {
    const div = h("div", { class: "answer" }); div.innerHTML = md(a.answer); box.append(div);       // md() escapes everything first
  }
  if (a.evidence && a.evidence.length) {
    const docId = state.docId, lis = [], located = lazy(() => api(`/api/documents/${docId}/locate`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: a.evidence.map(e => ({ unit: e.unit, quote: e.quote })) }) }).then(r => r.results));
    const sqlOnly = e => String(e.unit).toLowerCase() === "sql";
    box.append(h("details", { class: "evidence" }, h("summary", { text: `Evidence (${a.evidence.length}): click an item to see it in the document` }),
      h("ul", {}, a.evidence.map((e, i) => { const li = h("li", { class: sqlOnly(e) ? "" : "ev", title: sqlOnly(e) ? "" : "Show in the document",
        onclick: sqlOnly(e) ? null : () => { lis.forEach(x => x.classList.remove("cur")); li.classList.add("cur"); openEvidence(docId, located, i); } },
        h("span", { class: "loc", text: `[${e.unit}] ${e.location}` }), " ", e.claim, " — ", h("q", { text: e.quote.length > 220 ? e.quote.slice(0, 220) + "…" : e.quote }),
        e.calculation ? h("div", { class: "muted", text: "calculation: " + e.calculation }) : null); lis.push(li); return li; }))));
  }
  if (a.issues && a.issues.length) box.append(h("div", { class: "issues" }, "Issues the check could not clear:", h("ul", {}, a.issues.map(i => h("li", { text: i })))));
}

async function ask(question) {
  const doc = state.docs.find(d => d.id === state.docId); if (!doc) return;
  const m = mode(); let schema = null;
  if (m === "structured") {
    try { schema = JSON.parse($("#schema").value); } catch (e) { $("#schema-error").textContent = "The schema is not valid JSON: " + e.message; return; }
  }
  state.busy = true; $("#send").hidden = true; $("#stop").hidden = false; $("#question").disabled = true;
  const threadId = state.docId;
  threadAdd(h("div", { class: "msg-user" }, h("span", { class: "tag", text: m === "structured" ? "structured" : "summary" }), question));
  const timeline = h("details", { class: "timeline", open: true }, h("summary", { text: "Processing" }));
  const working = h("div", { class: "working", text: "Working…" });
  const final = h("div", { class: "final" }), stats = h("div", { class: "stats" });
  const panel = h("div", { class: "panel" }, timeline, working, final, stats);
  threadAdd(h("div", { class: "msg-bot" }, panel));
  const calls = {}; let nCalls = 0;
  state.ctrl = new AbortController();

  const on = ev => {
    const t = secs(ev.t);
    switch (ev.type) {
      case "start": timeline.append(stepRow("info", t, `Started (${ev.mode}) on ${ev.document}: ${ev.units} units${ev.tables.length ? ", SQL tables: " + ev.tables.join(", ") : ""}`)); break;
      case "trace": timeline.append(stepRow("info", t, "Langfuse trace " + ev.trace_id)); break;
      case "model": {
        const parts = [`Model call #${ev.step}: ${ev.input_tokens.toLocaleString()} in / ${ev.output_tokens.toLocaleString()} out tokens`, ev.tool_calls ? `, calling ${ev.tool_calls} tool${ev.tool_calls > 1 ? "s" : ""}` : ", no tool call"];
        const row = stepRow("model", t, parts.join(""));
        if (ev.text) row.append(h("pre", { text: ev.text })); timeline.append(row); break;
      }
      case "tool_call": {
        nCalls++;
        const d = h("details", { class: "tool running", open: ev.name === "give_answer" },
          h("summary", {}, h("span", { class: "t", text: t }), h("span", { class: "fn", text: ev.name }), h("span", { class: "argsum", text: argSummary(ev.args) }), h("span", { class: "res", text: "running" })),
          h("div", { class: "body" }, h("h4", { text: "Arguments" }), h("pre", { text: JSON.stringify(ev.args, null, 2) })));
        calls[ev.id] = d; timeline.append(d); break;
      }
      case "tool_result": {
        const d = calls[ev.id]; if (!d) break;
        d.classList.remove("running"); d.classList.add(ev.rejected ? "rejected" : ev.error ? "failed" : "done");
        $(".res", d).textContent = ev.rejected ? `rejected · ${ev.ms} ms` : ev.error ? `error · ${ev.ms} ms` : `${ev.ms} ms · ${ev.chars.toLocaleString()} chars`;
        if (ev.rejected) d.open = true;
        $(".body", d).append(h("h4", { text: "Result" }), h("pre", { text: ev.output })); break;
      }
      case "answer": working.remove(); renderAnswer(final, ev); break;
      case "error": working.remove(); timeline.append(stepRow("err", t, "Error: " + ev.message)); final.append(h("div", { class: "issues", text: ev.message })); break;
      case "done":
        working.remove(); timeline.firstChild.textContent = `Processing (${nCalls} tool call${nCalls === 1 ? "" : "s"}, ${secs(ev.seconds)})`;
        stats.textContent = [`${ev.model_calls} model calls`, `${ev.tool_calls} tool calls`, ev.rejections ? `${ev.rejections} rejection${ev.rejections > 1 ? "s" : ""}` : null,
          `${(ev.input_tokens || 0).toLocaleString()} in / ${(ev.output_tokens || 0).toLocaleString()} out tokens`, `about $${(ev.cost_usd || 0).toFixed(3)}`, secs(ev.seconds)].filter(Boolean).join(" · ");
        break;
    }
    if (state.docId === threadId) scrollDown();
  };

  try {
    const res = await fetch(`/api/documents/${threadId}/ask`, { method: "POST", headers: { "Content-Type": "application/json" }, signal: state.ctrl.signal,
      body: JSON.stringify({ question, mode: m, output_schema: schema }) });
    if (!res.ok) { let d = res.statusText; try { d = (await res.json()).detail || d; } catch (_) {} throw new Error(typeof d === "string" ? d : JSON.stringify(d)); }
    const reader = res.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { done, value } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true }); let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        for (const line of block.split("\n")) if (line.startsWith("data: ")) on(JSON.parse(line.slice(6)));
      }
    }
  } catch (e) {
    working.remove();
    final.append(h("div", { class: "issues", text: e.name === "AbortError" ? "Stopped." : "Request failed: " + e.message }));
  } finally {
    state.busy = false; state.ctrl = null; $("#send").hidden = false; $("#stop").hidden = true;
    $("#question").disabled = !state.docId; $("#send").disabled = !state.docId; $("#question").focus();
  }
}

// ---------------------------------------------------------------- document viewer + evidence highlighting
const lazy = fn => { let p; return () => (p ||= fn()); };
const V = { docId: null, info: null, page: 1, offset: 0, marks: [], active: -1 };
const UNITS_PER_VIEW = 20;

function setViewerOpen(on) { $("#viewer").hidden = !on; $(".app").classList.toggle("with-viewer", on); }
function vNote(text, warn) { const n = $("#v-note"); n.textContent = text || ""; n.classList.toggle("warn", !!warn); }

async function openViewer(docId) {
  if (V.docId !== docId || !V.info) { V.info = await api(`/api/documents/${docId}/view`); V.docId = docId; V.marks = []; V.active = -1; V.page = 1; V.offset = 0; }
  $("#v-title").textContent = V.info.name; setViewerOpen(true); await renderView();
}

async function openEvidence(docId, located, i) {
  try {
    await openViewer(docId);
    V.marks = await located(); V.active = i;
    const r = V.marks[i];
    if (r.kind === "pdf") V.page = r.page; else if (r.kind === "text") V.offset = Math.floor(r.index / UNITS_PER_VIEW) * UNITS_PER_VIEW;
    await renderView();
    vNote(r.found ? (r.source ? `Highlighted from the ${r.source}.` : "") : r.note, !r.found);
  } catch (e) { vNote("Could not open the evidence: " + e.message, true); }
}

async function renderView() {
  const body = $("#v-body"), info = V.info; body.replaceChildren(); vNote("");
  const goto = d => { if (info.kind === "pdf") V.page = Math.min(Math.max(1, V.page + d), info.pages); else V.offset = Math.min(Math.max(0, V.offset + d * UNITS_PER_VIEW), Math.max(0, info.units - 1)); renderView(); };
  $("#v-prev").onclick = () => goto(-1); $("#v-next").onclick = () => goto(1);
  if (info.kind === "pdf") {
    $("#v-pos").textContent = `page ${V.page} / ${info.pages}`;
    $("#v-prev").disabled = V.page <= 1; $("#v-next").disabled = V.page >= info.pages;
    const pg = h("div", { class: "pg" }), img = h("img", { alt: `page ${V.page}`, src: `/api/documents/${V.docId}/pages/${V.page}.png?width=1100` });
    pg.append(img);
    V.marks.forEach((m, i) => { if (m.kind === "pdf" && m.page === V.page) for (const b of m.boxes || [])
      pg.append(h("div", { class: "hl" + (i === V.active ? " on" : ""), style: `left:${b[0] * 100}%;top:${b[1] * 100}%;width:${(b[2] - b[0]) * 100}%;height:${(b[3] - b[1]) * 100}%` })); });
    body.append(pg);
    const jump = () => { const on = $(".hl.on", pg) || $(".hl", pg); if (on) on.scrollIntoView({ block: "center", behavior: "smooth" }); };
    if (img.complete) jump(); else img.addEventListener("load", jump);
  } else {
    const data = await api(`/api/documents/${V.docId}/units?offset=${V.offset}&limit=${UNITS_PER_VIEW}`);
    $("#v-pos").textContent = `units ${V.offset + 1}-${V.offset + data.units.length} / ${data.total}`;
    $("#v-prev").disabled = V.offset <= 0; $("#v-next").disabled = V.offset + UNITS_PER_VIEW >= data.total;
    vNote("This file type has no page layout: the parsed text of each unit is shown.");
    for (const u of data.units) {
      const marks = V.marks.map((m, i) => ({ m, i })).filter(x => x.m.kind === "text" && x.m.unit === u.id && x.m.found).sort((a, b) => a.m.start - b.m.start);
      const pre = h("pre"); let pos = 0;
      for (const { m, i } of marks) {
        if (m.start < pos) continue;                                  // overlapping marks: keep the first
        pre.append(u.text.slice(pos, m.start)); pre.append(h("mark", { class: i === V.active ? "on" : "", text: u.text.slice(m.start, m.end) })); pos = m.end;
      }
      pre.append(u.text.slice(pos));
      const card = h("div", { class: "vunit" + (marks.some(x => x.i === V.active) ? " on" : ""), id: "vu-" + u.id }, h("div", { class: "lab", text: `[${u.id}] ${u.label}` }), pre);
      body.append(card);
    }
    const on = $(".vunit.on", body) || $("mark", body); if (on) on.scrollIntoView({ block: "center" });
  }
}

// ---------------------------------------------------------------- start
async function init() {
  initMode();
  const dz = $("#dropzone"), input = $("#file");
  input.addEventListener("change", () => { if (input.files[0]) upload(input.files[0]); input.value = ""; });
  ["dragenter", "dragover"].forEach(n => dz.addEventListener(n, e => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach(n => dz.addEventListener(n, e => { e.preventDefault(); dz.classList.remove("over"); }));
  dz.addEventListener("drop", e => { if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
  $("#composer").addEventListener("submit", e => { e.preventDefault(); const q = $("#question").value.trim(); if (!q || state.busy) return; $("#question").value = ""; ask(q); });
  $("#question").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); } });
  $("#stop").addEventListener("click", () => state.ctrl && state.ctrl.abort());
  $("#v-close").addEventListener("click", () => setViewerOpen(false));
  try {
    const hd = await api("/api/health");
    $("#accepts").textContent = hd.supported_extensions.join("  ").toUpperCase();
    $("#status").textContent = `Model ${hd.model}${hd.model_configured ? "" : " (NOT CONFIGURED: see .env.example)"} · Langfuse ${hd.langfuse ? "on" : "off"}`;
    if (!hd.model_configured) $("#status").classList.add("error");
  } catch (e) { $("#status").textContent = "Cannot reach the API: " + e.message; }
  await refreshDocs();
}
init();
