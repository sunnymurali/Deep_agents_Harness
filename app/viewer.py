"""DOCUMENT VIEWER + EVIDENCE HIGHLIGHTING.  Nothing here calls a model, and nothing calls Azure: the app never pays for highlighting.

Where the boxes come from
  * PDF with a text layer       -> PyMuPDF knows where every word is (free, local).
  * PDF read by an OCR engine   -> the engine's own word boxes, taken from the raw result it already cached on disk when the file was
                                   uploaded (Azure CU: cu_<analyzer>.json). If that cache is gone the engine is NOT called again;
                                   the quote is simply not outlined and the page is still shown.
  * DOCX / TXT / CSV / XLSX     -> no page geometry exists; the viewer shows the parsed text of each unit and marks the quote in it.

Endpoints (added to the app by `add_viewer_routes`)
  GET  /api/documents/{id}/view                  what the viewer needs: kind, number of pages or units, where boxes come from
  GET  /api/documents/{id}/pages/{n}.png?width=  one PDF page as an image (rendered by PyMuPDF)
  GET  /api/documents/{id}/units?offset=&limit=  parsed units as text (the viewer for non-PDF files)
  POST /api/documents/{id}/locate                {items: [{unit, quote}]} -> where each quote is: page + boxes, or unit + character range

Boxes are fractions of the page (0..1, top left origin), so the overlay works at any zoom.
"""
import logging
import re
import unicodedata
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

log = logging.getLogger("app.viewer")

MAX_ITEMS = 60
MIN_PIECE = 8          # when a whole quote is not found, pieces shorter than this many letters/digits are too ambiguous to outline


# ---- matching: letters and digits only, so markdown pipes, spacing, hyphen kinds and OCR word splits do not matter ----------
def squash(text: str):
    """(text reduced to lowercase letters and digits, raw index of each kept character)."""
    chars, idx = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch).lower():
            if c.isalnum():
                chars.append(c)
                idx.append(i)
    return "".join(chars), idx


def quote_pieces(quote: str):
    """The whole quote first, then its lines / table cells, so a quote the page only partly shows still outlines what is there."""
    whole = squash(quote)[0]
    out = [whole] if whole else []
    parts = [squash(p)[0] for p in re.split(r"[\n|]+", quote)]
    out += [p for p in parts if len(p) >= MIN_PIECE and p != whole]
    return out


def find_range(text: str, quote: str):
    """(start, end) character range of the quote in `text`, or None. Used for the text viewer."""
    flat, idx = squash(text)
    for piece in quote_pieces(quote):
        a = flat.find(piece)
        if a >= 0:
            start, end = idx[a], idx[a + len(piece) - 1] + 1
            while end < len(text) and text[end] in "%)]":          # keep a unit sign or closing bracket with its number
                end += 1
            while start > 0 and text[start - 1] in "$(\u20ac\u00a3[":
                start -= 1
            return start, end
    return None


def find_word_runs(words, quote: str):
    """words = [(text, box)] in reading order. Returns the sorted indices of the words that make up the quote ([] = not found).
    The page's words and the quote are both reduced to letters and digits, so OCR splitting "$1,200" in two does not matter."""
    flat, owner = [], []
    for i, (t, _box) in enumerate(words):
        s = squash(t)[0]
        flat.append(s)
        owner += [i] * len(s)
    joined = "".join(flat)
    hit = set()
    for k, piece in enumerate(quote_pieces(quote)):
        a = joined.find(piece)
        if a >= 0:
            hit.update(owner[a:a + len(piece)])
            if k == 0:
                break                              # the whole quote was found: no need for its pieces
    return sorted(hit)


def line_boxes(words, picked):
    """One rectangle per text line out of the picked words (neighbours on the same line are merged)."""
    boxes, cur = [], None
    for i in picked:
        b = words[i][1]
        if cur and abs((b[1] + b[3]) / 2 - (cur[1] + cur[3]) / 2) <= 0.6 * max(cur[3] - cur[1], 1e-6) and b[0] >= cur[0] - 0.01:
            cur = [min(cur[0], b[0]), min(cur[1], b[1]), max(cur[2], b[2]), max(cur[3], b[3])]
        else:
            if cur:
                boxes.append(cur)
            cur = list(b)
    if cur:
        boxes.append(cur)
    return [[round(min(max(v, 0.0), 1.0), 5) for v in b] for b in boxes]


# ---- where the page words come from ---------------------------------------------------------------------------------------
def local_words(pdf_path, page_no):
    """[(word, (x0, y0, x1, y1))] of one PDF page from its text layer, boxes as fractions of the page as it is displayed."""
    import pymupdf
    with pymupdf.open(pdf_path) as pdf:
        if not 1 <= page_no <= len(pdf):
            return []
        page = pdf[page_no - 1]
        rect, rot = page.rect, page.rotation_matrix
        out = []
        for x0, y0, x1, y1, w, *_ in page.get_text("words"):
            r = pymupdf.Rect(x0, y0, x1, y1) * rot
            out.append((w, ((r.x0 - rect.x0) / rect.width, (r.y0 - rect.y0) / rect.height, (r.x1 - rect.x0) / rect.width, (r.y1 - rect.y0) / rect.height)))
        return out


class Viewer:
    """Finds quotes in a stored document. One instance per app; `engine` is the OCR engine (or None)."""

    def __init__(self, store, engine=None):
        self.store, self.engine = store, engine
        self._engine_pages: dict = {}          # doc id -> {page number: [(word, box)]} or None when the engine's cache is not there

    def _engine_words(self, entry, page_no):
        doc_id = entry.id
        if doc_id not in self._engine_pages:
            pages = None
            read = getattr(self.engine, "cached_pages", None)
            if read:
                try:
                    got = read(Path(entry.doc.path), Path(entry.doc.path).parent / "cache", with_words=True)
                    if got:
                        pages = {p.number: [(w.text, w.box) for w in p.words] for p in got}
                except Exception as e:
                    log.warning("viewer: could not read the %s word boxes of %s: %s", self.engine.name, entry.name, e)
            self._engine_pages[doc_id] = pages
        pages = self._engine_pages[doc_id]
        return None if pages is None else pages.get(page_no, [])

    def forget(self, doc_id):
        self._engine_pages.pop(doc_id, None)

    def pdf_words(self, entry, page_no):
        """(words, source). Scanned pages read by an OCR engine use the engine's boxes; everything else the text layer."""
        if entry.doc.engine != "local" and self.engine is not None and entry.doc.engine == self.engine.name:
            words = self._engine_words(entry, page_no)
            if words is not None:
                return words, entry.doc.engine
            log.info("viewer: no cached %s result for %s; not outlining quotes on its pages", entry.doc.engine, entry.name)
            return [], None
        return local_words(entry.doc.path, page_no), "text layer"

    def locate(self, entry, unit_id, quote):
        res = {"unit": unit_id, "found": False}
        if str(unit_id).lower() == "sql":
            return {**res, "kind": "sql", "note": "this evidence comes from a SQL result, not from the document"}
        unit = entry.doc.index.get(unit_id)
        if unit is None:
            return {**res, "kind": "none", "note": "no such unit"}
        if entry.doc.kind == "pdf" and unit.page:
            words, source = self.pdf_words(entry, unit.page)
            picked = find_word_runs(words, quote) if words else []
            return {**res, "kind": "pdf", "page": unit.page, "label": unit.label, "found": bool(picked), "source": source,
                    "boxes": line_boxes(words, picked) if picked else [],
                    "note": "" if picked else "the page is shown, but this quote could not be outlined on it"}
        span = find_range(unit.text, quote)
        return {**res, "kind": "text", "label": unit.label, "index": int(unit_id[1:]) - 1 if unit_id[1:].isdigit() else 0,
                "found": bool(span), "start": span[0] if span else None, "end": span[1] if span else None,
                "note": "" if span else "the unit is shown, but this quote could not be marked in it"}


# ---- routes ---------------------------------------------------------------------------------------------------------------
class LocateItem(BaseModel):
    unit: str = Field(max_length=40)
    quote: str = Field(max_length=6000)


class LocateRequest(BaseModel):
    items: list[LocateItem] = Field(max_length=MAX_ITEMS)


def add_viewer_routes(app: FastAPI, store, engine=None) -> Viewer:
    viewer = Viewer(store, engine)

    def entry_or_404(doc_id):
        e = store.get(doc_id)
        if not e:
            raise HTTPException(404, "no such document")
        return e

    @app.get("/api/documents/{doc_id}/view")
    def view_info(doc_id: str):
        e = entry_or_404(doc_id)
        d = e.doc
        info = {"id": e.id, "name": e.name, "kind": d.kind, "units": len(d.units)}
        if d.kind == "pdf":
            import pymupdf
            with pymupdf.open(d.path) as pdf:
                info["pages"] = len(pdf)
            info["highlight_source"] = d.engine if d.engine != "local" else "text layer"
        return info

    @app.get("/api/documents/{doc_id}/pages/{page_no}.png")
    def page_image(doc_id: str, page_no: int, width: int = Query(900, ge=200, le=2400)):
        e = entry_or_404(doc_id)
        if e.doc.kind != "pdf":
            raise HTTPException(404, "only PDF files have page images")
        import pymupdf
        with pymupdf.open(e.doc.path) as pdf:
            if not 1 <= page_no <= len(pdf):
                raise HTTPException(404, f"the file has {len(pdf)} pages")
            page = pdf[page_no - 1]
            png = page.get_pixmap(matrix=pymupdf.Matrix(width / page.rect.width, width / page.rect.width), alpha=False).tobytes("png")
        return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/documents/{doc_id}/units")
    def units(doc_id: str, offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
        e = entry_or_404(doc_id)
        items = e.doc.units[offset:offset + limit]
        return {"total": len(e.doc.units), "offset": offset, "units": [{"id": u.id, "label": u.label, "page": u.page, "text": u.text} for u in items]}

    @app.post("/api/documents/{doc_id}/locate")
    def locate(doc_id: str, req: LocateRequest):
        e = entry_or_404(doc_id)
        results = [viewer.locate(e, it.unit, it.quote) for it in req.items]
        log.info("locate doc=%s: %d of %d quotes found", doc_id, sum(r["found"] for r in results), len(results))
        return {"results": results}

    return viewer
