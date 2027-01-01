"""Document viewer + evidence highlighting: matching, boxes from the text layer and from the cached CU result, page images, text units.
No network, no model."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.engines.cu import ContentUnderstandingEngine
from app.main import create_app
from app.viewer import find_range, find_word_runs, line_boxes, squash
from test_engines import digital_pdf, image_only_pdf, make_result


def client(tmp_path, engine=None):
    return TestClient(create_app(Settings(data_dir=tmp_path / "data", ocr_mode="auto"), engine=engine))


def upload(c, path, ctype="application/pdf"):
    r = c.post("/api/documents", files={"file": (path.name, open(path, "rb"), ctype)})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def locate(c, doc_id, unit, quote):
    r = c.post(f"/api/documents/{doc_id}/locate", json={"items": [{"unit": unit, "quote": quote}]})
    assert r.status_code == 200, r.text
    return r.json()["results"][0]


# ---- matching ------------------------------------------------------------------------------------------
def test_squash_ignores_case_spacing_and_punctuation():
    assert squash("Revenue | $1,250.5")[0] == "revenue12505"
    text = "Header\n| Revenue | $1,250 |"
    a, b = find_range(text, "revenue | 1,250")
    assert text[a:b] == "Revenue | $1,250"


def test_word_runs_survive_ocr_splitting_a_number():
    words = [("Net", (0.1, 0.1, 0.2, 0.15)), ("income", (0.21, 0.1, 0.4, 0.15)), ("$1,", (0.5, 0.1, 0.55, 0.15)), ("250", (0.56, 0.1, 0.6, 0.15)),
             ("other", (0.1, 0.3, 0.2, 0.35))]
    picked = find_word_runs(words, "Net income | $1,250")
    assert picked == [0, 1, 2, 3]
    assert line_boxes(words, picked) == [[0.1, 0.1, 0.6, 0.15]]                       # one line, one rectangle


def test_two_lines_give_two_rectangles_and_a_missing_quote_gives_none():
    words = [("alpha", (0.1, 0.1, 0.2, 0.15)), ("beta", (0.1, 0.3, 0.2, 0.35))]
    assert len(line_boxes(words, find_word_runs(words, "alpha beta"))) == 2
    assert find_word_runs(words, "gamma delta") == []


def test_a_quote_the_page_only_partly_shows_still_marks_the_part_it_has():
    words = [("Revenue", (0.1, 0.1, 0.3, 0.15)), ("1250", (0.4, 0.1, 0.5, 0.15))]
    assert find_word_runs(words, "Revenue 1250\nsomething that is not on the page at all") == [0, 1]


# ---- PDF with a text layer ---------------------------------------------------------------------------
def test_text_layer_pdf_gets_boxes_on_the_right_page(tmp_path):
    f = digital_pdf(tmp_path / "d.pdf")
    with client(tmp_path) as c:
        doc = upload(c, f)
        assert c.get(f"/api/documents/{doc}/view").json()["pages"] == 2
        r = locate(c, doc, "u002", "Second page also has real text")
        assert r["found"] and r["page"] == 2 and r["source"] == "text layer"
        x0, y0, x1, y1 = r["boxes"][0]
        assert 0 < x0 < x1 < 1 and 0 < y0 < y1 < 1
        assert not locate(c, doc, "u001", "a quote that is not on the page")["found"]


def test_page_image_is_a_png_and_bad_pages_are_404(tmp_path):
    f = digital_pdf(tmp_path / "d.pdf")
    with client(tmp_path) as c:
        doc = upload(c, f)
        r = c.get(f"/api/documents/{doc}/pages/1.png?width=400")
        assert r.status_code == 200 and r.content[:8] == b"\x89PNG\r\n\x1a\n"
        assert c.get(f"/api/documents/{doc}/pages/9.png").status_code == 404
        assert c.get("/api/documents/nope/pages/1.png").status_code == 404


# ---- scanned PDF read by CU: boxes come from the cached result, with no second service call --------------
def test_scanned_pdf_uses_the_cached_cu_word_boxes_and_never_calls_the_service(tmp_path):
    calls = []
    eng = ContentUnderstandingEngine("https://x/", "k", analyze_fn=lambda p: calls.append(p) or make_result())
    src = image_only_pdf(tmp_path / "scan.pdf")
    with client(tmp_path, eng) as c:
        doc = upload(c, src)
        assert len(calls) == 1
        r = locate(c, doc, "u001", "Account A-77")
        assert r["found"] and r["source"] == "cu" and r["page"] == 1
        assert r["boxes"] == [[0.125, 0.2, 0.625, 0.3]]            # CU polygons (inches) as fractions of the 8 x 10 in page
        assert len(calls) == 1                                       # highlighting is free
        # the cache is gone: the quote is not outlined, the page is still shown, and the service is still not called
        for f in (tmp_path / "data" / "uploads" / doc / "cache").glob("cu_*.json"):
            f.unlink()
        c.delete(f"/api/documents/{doc}")
    assert len(calls) == 1


def test_scanned_pdf_without_cache_is_not_outlined_but_still_answers(tmp_path):
    eng = ContentUnderstandingEngine("https://x/", "k", analyze_fn=lambda p: make_result())
    src = image_only_pdf(tmp_path / "scan.pdf")
    with client(tmp_path, eng) as c:
        doc = upload(c, src)
        for f in (tmp_path / "data" / "uploads" / doc / "cache").glob("cu_*.json"):
            f.unlink()
        c.app.state  # keep the client alive
        r = locate(c, doc, "u001", "Account A-77")
        assert not r["found"] and r["page"] == 1 and "could not be outlined" in r["note"]


# ---- non-PDF files: text units with a character range -----------------------------------------------
def test_docx_quote_gets_a_character_range_in_its_unit(tmp_path, docx_path):
    with client(tmp_path) as c:
        doc = upload(c, docx_path, "application/octet-stream")
        info = c.get(f"/api/documents/{doc}/view").json()
        assert info["kind"] == "docx" and "pages" not in info
        r = locate(c, doc, "u001", "Acme | 40%")
        assert r["kind"] == "text" and r["found"] and r["index"] == 0
        text = c.get(f"/api/documents/{doc}/units").json()["units"][0]["text"]
        assert text[r["start"]:r["end"]] == "Acme | 40%"


def test_sql_evidence_and_unknown_units_are_reported_not_crashed(tmp_path, xlsx_path):
    with client(tmp_path) as c:
        doc = upload(c, xlsx_path, "application/octet-stream")
        assert locate(c, doc, "sql", "x")["kind"] == "sql"
        assert locate(c, doc, "u999", "x")["kind"] == "none"
        assert locate(c, doc, "u001", "ACME sales report")["found"]
        assert c.get(f"/api/documents/{doc}/units?offset=0&limit=1").json()["total"] >= 1
        assert c.post(f"/api/documents/{doc}/locate", json={"items": [{"unit": "u001", "quote": "x"}] * 61}).status_code == 422
