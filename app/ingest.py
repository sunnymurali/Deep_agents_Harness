"""INGEST: file -> Document made of "units". No model, no agent, nothing is written; the file is only read.
Supported: .pdf  .docx  .txt/.md  .csv  .xlsx/.xlsm   (images and old .doc/.xls are future enhancements)

This is the ingest cell of Langchain_deep_agents.ipynb, unchanged in behavior.
"""
import csv
import datetime as dt
import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from .engines.base import EngineError

log = logging.getLogger("app.ingest")

CHUNK_CHARS = 3500            # target size of one unit (a PDF page is kept whole up to 12,000)
SEPS = ["\n\n", "\n", " ", ""]   # recursive chunking: try paragraphs first, then lines, then words, then raw characters


@dataclass
class Unit:
    id: str         # what the agent cites, e.g. "u012"
    label: str      # where it is in the file: 'page 12', 'section "Risks", paras 3-7', 'lines 40-80', 'sheet "Q1" rows 2-40'
    text: str
    page: Optional[int] = None    # page number, when the unit comes from a paged file (PDF): used to find it on the page


@dataclass
class Document:
    path: str
    kind: str                                    # pdf | docx | txt | csv | xlsx
    units: list = field(default_factory=list)
    index: dict = field(default_factory=dict)    # id -> Unit
    tables: dict = field(default_factory=dict)   # spreadsheets and CSV: table name -> DataFrame (column _row = row number in the sheet)
    table_info: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    engine: str = "local"                        # who read the file: "local" (built-in parsers) or an OCR engine's name, e.g. "cu"

    def add(self, label, text, page=None):
        u = Unit(f"u{len(self.units) + 1:03d}", label, text, page)
        self.units.append(u)
        self.index[u.id] = u


def recursive_split(text, size=CHUNK_CHARS, seps=SEPS):
    """Split text into pieces of at most `size` characters, cutting at the biggest separator that works."""
    if len(text) <= size:
        return [text]
    sep, rest = seps[0], seps[1:]
    if sep == "":
        return [text[i:i + size] for i in range(0, len(text), size)]
    out, cur = [], None
    for p in text.split(sep):
        if len(p) > size:                                   # this piece alone is too big: flush, then split it with the next separator
            if cur is not None:
                out.append(cur)
                cur = None
            out += recursive_split(p, size, rest)
        elif cur is None:
            cur = p
        elif len(cur) + len(sep) + len(p) <= size:
            cur += sep + p
        else:
            out.append(cur)
            cur = p
    if cur is not None:
        out.append(cur)
    return out


def _pack(blocks, size=CHUNK_CHARS, prefix=""):
    """blocks = [(number, text)] in order. Packs neighbours into chunks of <= size characters; a block that is bigger
    than that is split recursively. Returns [(first_number, last_number, part, text)] (part > 0 only for a split block)."""
    room = max(200, size - len(prefix))
    out, cur, cur_len, first, last = [], [], 0, None, None

    def flush():
        nonlocal cur, cur_len, first, last
        if cur:
            out.append((first, last, 0, prefix + "\n".join(cur)))
        cur, cur_len, first, last = [], 0, None, None

    for num, text in blocks:
        if len(text) > room:
            flush()
            for k, part in enumerate(recursive_split(text, room), 1):
                out.append((num, num, k, prefix + part))
            continue
        if cur and cur_len + 1 + len(text) > room:
            flush()
        if first is None:
            first = num
        cur.append(text)
        cur_len += len(text) + 1
        last = num
    flush()
    return out


def _span(word, a, b, part=0):
    s = f"{word} {a}" if a == b else f"{word}s {a}-{b}"
    return s + (f" (part {part})" if part else "")


def _read_text(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


# ---- PDF: one unit per page --------------------------------------------------------------------------
LOW_CONFIDENCE = 0.85         # an OCR page whose words average below this gets a warning


def _add_pages(doc, pages):
    """pages = [(number, text)]: one unit per page (a page over 12,000 characters is split)."""
    for n, text in pages:
        parts = recursive_split(text, 12000)
        for k, part in enumerate(parts, 1):
            doc.add(f"page {n}" + (f" (part {k})" if len(parts) > 1 else ""), part, page=n)


def _pages_note(pages):
    return f"{pages[:15]}{' ...' if len(pages) > 15 else ''}"


def _ingest_pdf(doc, engine=None, mode="auto", cache_dir=None):
    """Local text layer first. If the PDF has scanned pages (no text, but an image) and an OCR engine is set, the engine reads the
    WHOLE file, so every page comes from one source. mode: off = never, auto = only for scanned pages, always = every PDF."""
    import pymupdf
    text_pages, empty, scanned = [], [], []
    with pymupdf.open(doc.path) as pdf:
        for n, page in enumerate(pdf, 1):
            text = page.get_text("text")
            if len(text.strip()) < 30:
                empty.append(n)
                if page.get_images():
                    scanned.append(n)
                continue
            text_pages.append((n, text))

    use_engine = engine is not None and (mode == "always" or (mode == "auto" and bool(scanned)))
    log.info("pdf %r: %d text pages, %d without text (%d of them scanned images); engine=%s mode=%s -> %s", Path(doc.path).name, len(text_pages),
             len(empty), len(scanned), engine.name if engine else None, mode, f"read with {engine.name}" if use_engine else "local text layer")
    if use_engine:
        try:
            read = engine.parse(Path(doc.path), cache_dir)
            ocr_pages = [(p.number, p.text) for p in read if len(p.text.strip()) >= 5]
            if not ocr_pages:
                raise EngineError(f"{engine.name} found no text in the file")
        except EngineError as e:
            if not text_pages:
                log.error("pdf %r: %s failed and there is no text layer to fall back on: %s", Path(doc.path).name, engine.name, e)
                raise ValueError(f"{e} (this PDF has no text layer, so there is nothing else to read)") from e
            log.warning("pdf %r: %s failed (%s); falling back to the text layer, pages %s NOT read", Path(doc.path).name, engine.name, e, _pages_note(empty))
            doc.warnings.append(f"{engine.name} could not read this file ({e}); using the text layer only, "
                                f"pages without text were NOT read: {_pages_note(empty)}")
        else:
            log.info("pdf %r: %s returned %d pages, %d with text", Path(doc.path).name, engine.name, len(read), len(ocr_pages))
            doc.engine = engine.name
            _add_pages(doc, ocr_pages)
            skipped = [p.number for p in read if len(p.text.strip()) < 5]
            doc.warnings.append(f"read with {engine.name} (OCR): {len(ocr_pages)} of {len(read)} pages have text")
            if skipped:
                doc.warnings.append(f"{len(skipped)} pages came back empty from {engine.name}: {_pages_note(skipped)}")
            weak = [p.number for p in read if p.confidence is not None and p.confidence < LOW_CONFIDENCE and len(p.text.strip()) >= 5]
            if weak:
                doc.warnings.append(f"low OCR confidence (below {LOW_CONFIDENCE}) on pages {_pages_note(weak)}; check figures there")
            return

    _add_pages(doc, text_pages)
    if empty:
        hint = ("set the OCR engine (see .env.example: AZURE_CU_*) to read them" if engine is None
                else "OCR_MODE is off; set it to auto to read them" if mode == "off" else "")
        doc.warnings.append(f"{len(empty)} pages have no text (scanned or image-only?){'; ' + hint if hint else ''}: {_pages_note(empty)}")


# ---- TXT: lines packed into chunks -------------------------------------------------------------------
def _ingest_txt(doc):
    lines = _read_text(doc.path).splitlines()
    for a, b, part, text in _pack([(i, ln) for i, ln in enumerate(lines, 1)]):
        if text.strip():
            doc.add(_span("line", a, b, part), text)


# ---- DOCX: sections (by heading) -> paragraphs and tables packed into chunks -------------------------
def _ingest_docx(doc):
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d = docx.Document(doc.path)
    sections, title, paras = [], "(start)", []
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, d)
            t = p.text.strip()
            if not t:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            if style.startswith("Heading") or style == "Title":
                if paras:
                    sections.append((title, paras))
                title, paras = t, []
            else:
                paras.append(t)
        elif tag == "tbl":
            rows = [" | ".join(c.text.strip() for c in r.cells) for r in Table(child, d).rows]
            paras.append("Table:\n" + "\n".join(rows))
    if paras:
        sections.append((title, paras))
    for title, paras in sections:
        for a, b, part, text in _pack(list(enumerate(paras, 1)), CHUNK_CHARS, prefix=title + "\n"):
            doc.add(f'section "{title}", ' + _span("para", a, b, part), text)


# ---- CSV and Excel: one table per sheet (for SQL) and row blocks as text (for search) ----------------
PLACEHOLDERS = {"", "-", "--", "\u2014", "n/a", "na", "nm", "n.m.", "none", "null", "nan", "#n/a"}


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        if v != v:
            return ""
        if v == int(v) and abs(v) < 1e15:
            return str(int(v))
    if isinstance(v, dt.datetime):
        return v.strftime("%Y-%m-%d") if v.time() == dt.time(0) else v.strftime("%Y-%m-%d %H:%M")
    if isinstance(v, dt.date):
        return v.isoformat()
    return str(v).strip()


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return None if v != v else float(v)
    s = "" if v is None else str(v).strip()
    if s.lower() in PLACEHOLDERS:
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[\s$\u20ac\u00a3%()]", "", s)
    if re.fullmatch(r"[-+]?\d{1,3}(\.\d{3})+,\d+", s):
        s = s.replace(".", "").replace(",", ".")      # 1.234,56
    elif re.fullmatch(r"[-+]?\d+,\d{1,2}", s):
        s = s.replace(",", ".")                       # 1,5 (decimal comma)
    try:
        x = float(s.replace(",", ""))
    except ValueError:
        return None
    return -x if neg else x


def _find_header(rows):
    """Index of the header row among the first 20 rows, or None. A header row has mostly filled, distinct, non-numeric text cells."""
    top = rows[:20]
    width = max((sum(1 for v in r if _fmt(v)) for _, r in top), default=0)
    for i, (_, r) in enumerate(top):
        vals = [v for v in r if _fmt(v)]
        if (len(vals) >= max(2, 0.6 * width) and all(isinstance(v, str) and _num(v) is None for v in vals)
                and len({_fmt(v) for v in vals}) == len(vals) and i + 1 < len(rows)):
            return i
    return None


def _build_table(rows, hi):
    width = max(len(r) for _, r in rows)
    hdr = rows[hi][1] if hi is not None else []
    names, seen = [], {}
    for j in range(width):
        n = (_fmt(hdr[j]) if j < len(hdr) else "") or f"col{j + 1}"
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    body = rows[hi + 1:] if hi is not None else rows
    data = {"_row": [rn for rn, _ in body]}
    for j, n in enumerate(names):
        col = [r[j] if j < len(r) else None for _, r in body]
        nonblank = [v for v in col if _fmt(v).lower() not in PLACEHOLDERS]
        if nonblank and sum(_num(v) is not None for v in nonblank) >= 0.8 * len(nonblank):
            data[n] = [_num(v) for v in col]                  # numbers; blanks and placeholders like NM become NaN
        else:
            data[n] = [_fmt(v) for v in col]
    return pd.DataFrame(data)


def _add_sheet(doc, sheet, rows):
    rows = [(rn, r) for rn, r in rows if any(_fmt(v) for v in r)]
    if not rows:
        return
    hi = _find_header(rows)
    df = _build_table(rows, hi)
    base = re.sub(r"\W+", "_", sheet).strip("_").lower() or "sheet"
    if base[0].isdigit():
        base = "t_" + base
    name, k = base, 2
    while name in doc.tables:
        name, k = f"{base}_{k}", k + 1
    doc.tables[name] = df
    totals = [int(rn) for rn, r in rows[(hi + 1 if hi is not None else 0):]
              if next((_fmt(v) for v in r if _fmt(v)), "").lower().startswith(("total", "grand total", "subtotal", "sum"))]
    doc.table_info[name] = {"sheet": sheet, "header_row": rows[hi][0] if hi is not None else None, "rows": len(df), "total_rows": totals}
    if totals:
        doc.warnings.append(f'sheet "{sheet}": row(s) {totals} look like totals - leave them out of sums')
    prefix = ("columns: " + " | ".join(df.columns[1:]) + "\n") if hi is not None else ""
    blocks = [(rn, f"r{rn}: " + " | ".join(_fmt(v) for v in r)) for rn, r in rows]
    for a, b, part, text in _pack(blocks, CHUNK_CHARS, prefix):
        doc.add(f'sheet "{sheet}" ' + _span("row", a, b, part), text)


def _ingest_xlsx(doc):
    import openpyxl
    wb = openpyxl.load_workbook(doc.path, data_only=True)      # cached values of formulas; the file is only read
    try:
        for ws in wb.worksheets:
            _add_sheet(doc, ws.title, [(r[0].row, [c.value for c in r]) for r in ws.iter_rows()])
    finally:
        wb.close()


def _ingest_csv(doc):
    text = _read_text(doc.path)
    try:
        dialect = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    _add_sheet(doc, "data", list(enumerate(csv.reader(io.StringIO(text), dialect), 1)))


# ---- entry point -------------------------------------------------------------------------------------
READERS = {".pdf": ("pdf", _ingest_pdf), ".docx": ("docx", _ingest_docx), ".txt": ("txt", _ingest_txt), ".md": ("txt", _ingest_txt),
           ".csv": ("csv", _ingest_csv), ".xlsx": ("xlsx", _ingest_xlsx), ".xlsm": ("xlsx", _ingest_xlsx)}
SUPPORTED_EXTENSIONS = sorted(READERS)


def ingest(path, engine=None, mode="auto", cache_dir=None):
    """File -> Document. engine: optional OCR / layout engine (see app/engines); mode: off | auto | always (used for PDFs);
    cache_dir: where the engine may keep its raw result so the same file is never paid for twice."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"not a file: {p}")
    ext = p.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}:
        raise ValueError("images are not supported yet (OCR is a future enhancement)")
    if ext in {".doc", ".xls"}:
        raise ValueError(f"old {ext} files are not supported; save the file as {ext}x first")
    if ext not in READERS:
        raise ValueError(f"unsupported file type {ext!r}; supported: {SUPPORTED_EXTENSIONS}")
    kind, reader = READERS[ext]
    doc = Document(str(p), kind)
    if kind == "pdf":
        reader(doc, engine, mode, cache_dir)
    else:
        reader(doc)
    if not doc.units:
        raise ValueError(f"no text found in {p.name}" + ("; " + doc.warnings[0] if doc.warnings else ""))
    return doc
