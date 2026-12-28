"""OCR / layout engines: the CU result -> pages conversion, when ingest uses an engine, the cache, and the API. No network."""
import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.engines import ENGINES, build_engine
from app.engines.base import EngineError, Page
from app.engines.cu import ContentUnderstandingEngine, pages_from_result
from app.evidence import check_evidence
from app.ingest import ingest
from app.main import create_app
from app.store import DocStore


# ---- test data ----------------------------------------------------------------------------------------
def make_result(encoding="codePoint", emoji=False):
    """A small CU result in the shape the service returns (page spans into one markdown string, a table with cells, word polygons)."""
    p1 = "# Trade order\n\nAccount A-77 buys 100 shares." + (" \U0001F600" if emoji else "") + "\n\n<!-- PageBreak -->\n\n"
    table = "<table>\n<tr><td>Item</td><td>Amount</td></tr>\n<tr><td>Revenue</td><td>1,250</td></tr>\n</table>"
    p2 = "<!-- PageHeader: Blotter -->\n\n" + table + "\n\nSmith &amp; Sons<!-- PageBreak -->"
    md = p1 + p2

    def u(s):                                           # length of s in the result's string encoding
        return len(s.encode("utf-16-le")) // 2 if encoding == "utf16" else len(s)

    t_off = u(p1 + p2[:p2.index("<table>")])
    cell = lambda r, c, text: {"rowIndex": r, "columnIndex": c, "content": text, "kind": "columnHeader" if r == 0 else "content"}
    return {
        "analyzerId": "prebuilt-layout", "apiVersion": "2025-11-01", "stringEncoding": encoding, "warnings": [],
        "contents": [{
            "kind": "document", "unit": "inch", "markdown": md, "startPageNumber": 1, "endPageNumber": 2,
            "pages": [
                {"pageNumber": 1, "width": 8.0, "height": 10.0, "spans": [{"offset": 0, "length": u(p1)}],
                 "words": [{"content": "Account", "confidence": 0.99, "source": "D(1,1,2,3,2,3,3,1,3)", "span": {"offset": 0, "length": 7}},
                           {"content": "A-77", "confidence": 0.60, "source": "D(1,4,2,5,2,5,3,4,3)", "span": {"offset": 8, "length": 4}}]},
                {"pageNumber": 2, "width": 8.0, "height": 10.0, "spans": [{"offset": u(p1), "length": u(p2)}], "words": []},
            ],
            "tables": [{"rowCount": 2, "columnCount": 2, "span": {"offset": t_off, "length": u(table)},
                        "cells": [cell(0, 0, "Item"), cell(0, 1, "Amount"), cell(1, 0, "Revenue"), cell(1, 1, "1,250")]}],
        }]}


def image_only_pdf(path, text="Scanned order. Account A-77 buys 100 shares."):
    """A PDF whose page is only a picture of text: no text layer, like a scan."""
    src = pymupdf.open()
    src.new_page().insert_text((72, 100), text, fontsize=14)
    pix = src[0].get_pixmap(dpi=80)
    out = pymupdf.open()
    pg = out.new_page(width=src[0].rect.width, height=src[0].rect.height)
    pg.insert_image(pg.rect, pixmap=pix)
    out.save(path)
    return path


def digital_pdf(path, pages=("First page has plenty of real text to read here.", "Second page also has real text in it, enough.")):
    d = pymupdf.open()
    for t in pages:
        d.new_page().insert_text((72, 100), t, fontsize=12)
    d.save(path)
    return path


class FakeEngine:
    name = "fake"

    def __init__(self, text="OCR text. Revenue | 1,250 for the quarter", fail=None):
        self.calls, self.text, self.fail = 0, text, fail

    def parse(self, path, cache_dir=None):
        self.calls += 1
        if self.fail:
            raise EngineError(self.fail)
        return [Page(1, self.text, 8.0, 10.0, "inch", 0.97)]


# ---- CU result -> pages -------------------------------------------------------------------------------
def test_pages_from_result_text_tables_and_comments():
    pages = pages_from_result(make_result())
    assert [p.number for p in pages] == [1, 2]
    assert "Account A-77 buys 100 shares." in pages[0].text
    assert "PageBreak" not in pages[0].text and "<!--" not in pages[1].text
    assert pages[1].text.startswith("Blotter")                                   # <!-- PageHeader: Blotter --> became its text
    assert "| Revenue | 1,250 |" in pages[1].text and "<table>" not in pages[1].text      # the table is pipe rows, so a quote can match
    assert "| Item | Amount |" in pages[1].text and "Smith & Sons" in pages[1].text      # html entity decoded
    assert pages[0].confidence == pytest.approx(0.795)


def test_words_are_boxes_as_fractions_of_the_page():
    words = pages_from_result(make_result(), with_words=True)[0].words
    assert [w.text for w in words] == ["Account", "A-77"]
    assert words[0].box == (0.125, 0.2, 0.375, 0.3)                              # x 1..3 of 8, y 2..3 of 10
    assert pages_from_result(make_result())[0].words == []                       # not built unless asked for


def test_other_string_encodings_give_the_same_pages():
    a = pages_from_result(make_result("codePoint", emoji=True))
    b = pages_from_result(make_result("utf16", emoji=True))                      # the emoji is 2 UTF-16 units but 1 code point
    assert [p.text for p in a] == [p.text for p in b]
    assert "| Revenue | 1,250 |" in b[1].text


def test_result_without_pages_is_a_clear_error():
    with pytest.raises(EngineError, match="no pages"):
        pages_from_result({"contents": []})


# ---- when ingest uses the engine ----------------------------------------------------------------------
def test_auto_uses_engine_only_for_scanned_pdfs(tmp_path):
    eng = FakeEngine()
    ingest(digital_pdf(tmp_path / "d.pdf"), engine=eng)
    assert eng.calls == 0                                                        # a digital PDF costs nothing

    doc = ingest(image_only_pdf(tmp_path / "s.pdf"), engine=eng)
    assert eng.calls == 1 and doc.engine == "fake"
    assert [(u.label, u.page) for u in doc.units] == [("page 1", 1)]
    assert "Revenue | 1,250" in doc.units[0].text
    assert any("read with fake" in w for w in doc.warnings)


def test_blank_page_without_an_image_does_not_trigger_ocr(tmp_path):
    eng = FakeEngine()
    d = pymupdf.open()
    d.new_page().insert_text((72, 100), "A page with enough real text to count as text.", fontsize=12)
    d.new_page()                                                                  # blank: no text, no image
    d.save(tmp_path / "b.pdf")
    doc = ingest(tmp_path / "b.pdf", engine=eng)
    assert eng.calls == 0 and doc.engine == "local" and any("no text" in w for w in doc.warnings)


def test_mode_off_and_always(tmp_path):
    s, d = image_only_pdf(tmp_path / "s.pdf"), digital_pdf(tmp_path / "d.pdf")
    eng = FakeEngine()
    with pytest.raises(ValueError, match="no text"):
        ingest(s, engine=eng, mode="off")
    assert eng.calls == 0
    assert ingest(d, engine=eng, mode="always").engine == "fake" and eng.calls == 1


def test_no_engine_keeps_todays_behaviour_with_a_hint(tmp_path):
    with pytest.raises(ValueError, match="AZURE_CU"):
        ingest(image_only_pdf(tmp_path / "s.pdf"))


def test_engine_failure_on_a_pure_scan_is_an_error_with_the_reason(tmp_path):
    with pytest.raises(ValueError, match="quota exceeded"):
        ingest(image_only_pdf(tmp_path / "s.pdf"), engine=FakeEngine(fail="quota exceeded"))


def test_engine_failure_on_a_mixed_pdf_keeps_the_text_pages(tmp_path):
    d = pymupdf.open()
    d.new_page().insert_text((72, 100), "A digital page with enough real text to count.", fontsize=12)
    src = pymupdf.open()
    src.new_page().insert_text((72, 100), "scanned page text", fontsize=14)
    pg = d.new_page()
    pg.insert_image(pg.rect, pixmap=src[0].get_pixmap(dpi=60))
    d.save(tmp_path / "m.pdf")
    doc = ingest(tmp_path / "m.pdf", engine=FakeEngine(fail="service down"))
    assert [u.page for u in doc.units] == [1] and doc.engine == "local"
    assert any("service down" in w and "NOT read" in w for w in doc.warnings)


def test_evidence_check_matches_a_table_quote_from_the_engine(tmp_path):
    doc = ingest(image_only_pdf(tmp_path / "s.pdf"), engine=FakeEngine())
    ev = [{"claim": "revenue", "unit": "u001", "quote": "Revenue | 1,250"}]
    assert check_evidence("Revenue was 1,250.", ev, doc) == []


# ---- the CU engine: configuration, cache, restart -----------------------------------------------------
def test_cu_engine_is_built_only_when_configured():
    assert build_engine(env={"OCR_ENGINE": "cu"}) is None                         # no endpoint/key: local parsers
    env = {"AZURE_CU_ENDPOINT": "https://example.invalid/", "CONTENT_UNDERSTANDING_KEY": "k"}
    e = build_engine(env=env)
    assert isinstance(e, ContentUnderstandingEngine) and e.analyzer == "prebuilt-layout" and e.api_version == "2025-11-01"
    assert build_engine(env={**env, "OCR_ENGINE": "none"}) is None
    with pytest.raises(ValueError, match="unknown OCR_ENGINE"):
        build_engine(env={"OCR_ENGINE": "nope"})
    assert "cu" in ENGINES


def test_raw_result_is_cached_and_reused(tmp_path):
    calls = []
    eng = ContentUnderstandingEngine("https://x/", "k", analyze_fn=lambda p: calls.append(p) or make_result())
    f = image_only_pdf(tmp_path / "s.pdf")
    cache = tmp_path / "cache"
    assert len(eng.parse(f, cache)) == 2 and len(calls) == 1
    assert (cache / "cu_prebuilt-layout.json").is_file()
    assert len(eng.parse(f, cache)) == 2 and len(calls) == 1                      # second time: from the cache
    (cache / "cu_prebuilt-layout.json").write_text("{not json")                   # a damaged cache is rebuilt, not fatal
    assert len(eng.parse(f, cache)) == 2 and len(calls) == 2


def test_a_restart_does_not_call_the_service_again(tmp_path):
    calls = []
    eng = ContentUnderstandingEngine("https://x/", "k", analyze_fn=lambda p: calls.append(p) or make_result())
    src = image_only_pdf(tmp_path / "src.pdf")
    store = DocStore(tmp_path / "data", engine=eng)
    entry = store.add("scan.pdf", open(src, "rb").read)
    assert len(calls) == 1 and entry.doc.engine == "cu"
    assert any("Revenue | 1,250" in u.text for u in entry.doc.units)

    again = DocStore(tmp_path / "data", engine=eng)                               # "restart": a new store over the same folder
    assert again.load_existing() == 1                                             # the cache sub-folder does not hide the document
    assert len(calls) == 1 and again.get(entry.id).doc.engine == "cu"


# ---- API ----------------------------------------------------------------------------------------------
def test_api_upload_of_a_scan_uses_the_engine(tmp_path):
    eng = FakeEngine()
    app = create_app(Settings(data_dir=tmp_path / "data", ocr_mode="auto"), engine=eng)
    with TestClient(app) as c:
        assert c.get("/api/health").json()["ocr_engine"] == "fake"
        src = image_only_pdf(tmp_path / "scan.pdf")
        r = c.post("/api/documents", files={"file": ("scan.pdf", open(src, "rb"), "application/pdf")})
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["engine"] == "fake" and body["unit_list"][0]["page"] == 1
        assert any("read with fake" in w for w in body["warnings"])


def test_api_without_an_engine_rejects_a_scan_with_a_hint(tmp_path):
    app = create_app(Settings(data_dir=tmp_path / "data"), engine=None)
    with TestClient(app) as c:
        assert c.get("/api/health").json()["ocr_engine"] is None
        src = image_only_pdf(tmp_path / "scan.pdf")
        r = c.post("/api/documents", files={"file": ("scan.pdf", open(src, "rb"), "application/pdf")})
        assert r.status_code == 422 and "AZURE_CU" in r.text


# ---- logging of the service call ---------------------------------------------------------------------
def test_the_log_shows_each_stage_of_a_service_call(tmp_path):
    from conftest import LOG_FILE
    marker = f"audit{tmp_path.name[-6:]}.pdf"
    eng = ContentUnderstandingEngine("https://myres.example/", "super-secret-key", analyze_fn=lambda p: make_result())
    app = create_app(Settings(data_dir=tmp_path / "data"), engine=eng)
    with TestClient(app) as c:
        src = image_only_pdf(tmp_path / marker)
        assert c.post("/api/documents", files={"file": (marker, open(src, "rb"), "application/pdf")}).status_code == 201
    store2 = DocStore(tmp_path / "data", engine=eng)
    store2.load_existing()
    for h in __import__("logging").getLogger("app").handlers:
        h.flush()
    mine = [l for l in LOG_FILE.read_text(encoding="utf-8").splitlines() if marker in l or "cu result cached" in l or "cu analyze done" in l]
    joined = "\n".join(mine)
    for needle in ("scanned images", "cu cache miss", "cu analyze start", "host=myres.example", "cu analyze done", "pages=2", "tables=1", "cu result cached", "cu cache hit"):
        assert needle in joined, needle
    assert "super-secret-key" not in LOG_FILE.read_text(encoding="utf-8")
