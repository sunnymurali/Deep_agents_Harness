"""Azure AI Content Understanding (prebuilt-layout) as a layout / OCR engine.

Two parts, kept apart so each can be tested and reused:
  * `pages_from_result(result)`  pure function: CU's result JSON -> list[Page]  (no network)
  * `ContentUnderstandingEngine` calls the service, keeps CU's raw result in the cache folder, and uses the function above.

The raw result (pages, words with polygons, tables, sections) is cached as cu_<analyzer>.json next to the upload, so a restart
re-reads it for free and the highlighting step can use the word boxes.

Configuration (env): AZURE_CU_ENDPOINT, AZURE_CU_KEY (or CONTENT_UNDERSTANDING_KEY), AZURE_CU_ANALYZER (default prebuilt-layout),
AZURE_CU_API_VERSION (default 2025-11-01), AZURE_CU_TIMEOUT_S (default 600).
"""
import bisect
import html
import json
import logging
import re
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from .base import EngineError, Page, Word

log = logging.getLogger("app.engines.cu")

DEFAULT_ANALYZER = "prebuilt-layout"
DEFAULT_API_VERSION = "2025-11-01"
_SOURCE = re.compile(r"D\(([^)]*)\)")


# ---- result JSON -> pages (pure) ----------------------------------------------------------------------
def _offsets(markdown, encoding):
    """Function that turns an offset in the result's string encoding into a Python (code point) index. CU's default is code points."""
    if encoding not in ("utf16", "utf8"):
        return lambda n: n
    width = (lambda ch: len(ch.encode("utf-16-le")) // 2) if encoding == "utf16" else (lambda ch: len(ch.encode("utf-8")))
    starts, pos = [], 0
    for ch in markdown:
        starts.append(pos)
        pos += width(ch)
    return lambda n: bisect.bisect_left(starts, n)          # an offset at the very end gives len(markdown)


def _cell(s):
    s = re.sub(r"<br\s*/?>", " ", s or "")
    return re.sub(r"\s+", " ", html.unescape(s)).replace("|", "\\|").strip()


def _table_md(t):
    """A CU table as Markdown pipe rows, built from its cells (so a quote like 'Revenue | 100' can match). None if it has no cells."""
    rows, cols = t.get("rowCount") or 0, t.get("columnCount") or 0
    if not rows or not cols or not t.get("cells"):
        return None
    grid = [[""] * cols for _ in range(rows)]
    for c in t["cells"]:
        r, k = c.get("rowIndex", 0), c.get("columnIndex", 0)
        if r < rows and k < cols:
            grid[r][k] = _cell(c.get("content", ""))
    out = ["| " + " | ".join(grid[0]) + " |", "|" + " --- |" * cols]
    out += ["| " + " | ".join(r) + " |" for r in grid[1:]]
    return "\n".join(out)


def _clean(text):
    text = re.sub(r"<!--\s*PageBreak\s*-->", "", text)
    text = re.sub(r"<!--\s*\w+\s*[:=]?\s*(.*?)\s*-->", lambda m: m.group(1).strip('"'), text)      # PageHeader: X -> X
    text = html.unescape(text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _box(source, width, height):
    m = _SOURCE.search(source or "")
    if not m or not width or not height:
        return None
    nums = [float(x) for x in m.group(1).split(",")]
    xs, ys = nums[1::2], nums[2::2]
    if not xs or not ys:
        return None
    return (round(min(xs) / width, 5), round(min(ys) / height, 5), round(max(xs) / width, 5), round(max(ys) / height, 5))


def pages_from_result(result: dict, with_words: bool = False) -> list:
    """CU result JSON -> [Page]. Text of a page = the slice of CU's markdown covered by the page's span, with each table inside it
    rewritten as pipe rows and the page comments (<!-- PageBreak --> and so on) removed."""
    contents = result.get("contents") or []
    c = next((x for x in contents if x.get("kind", "document") == "document"), contents[0] if contents else None)
    if not c or not c.get("pages"):
        raise EngineError("Content Understanding returned no pages (is the analyzer a layout or document analyzer?)")
    md = c.get("markdown") or ""
    cp = _offsets(md, result.get("stringEncoding"))
    tables = sorted((t for t in c.get("tables") or [] if t.get("span")), key=lambda t: t["span"]["offset"])
    out = []
    for i, p in enumerate(c["pages"]):
        n, w, h = p.get("pageNumber", i + 1), p.get("width"), p.get("height")
        spans = p.get("spans") or []
        if spans:
            a, b = cp(spans[0]["offset"]), cp(spans[0]["offset"] + spans[0]["length"])
            parts, pos = [], a
            for t in tables:
                o, e = cp(t["span"]["offset"]), cp(t["span"]["offset"] + t["span"]["length"])
                if o >= pos and e <= b and (tm := _table_md(t)):
                    parts += [md[pos:o], tm]
                    pos = e
            parts.append(md[pos:b])
            text = _clean("".join(parts))
        else:
            text = _clean("\n".join(ln.get("content", "") for ln in p.get("lines") or []))
        conf = [x["confidence"] for x in p.get("words") or [] if x.get("confidence") is not None]
        words = []
        if with_words:
            for x in p.get("words") or []:
                bx = _box(x.get("source"), w, h)
                if bx and x.get("content"):
                    words.append(Word(x["content"], bx))
        out.append(Page(n, text, w, h, c.get("unit") or "", round(sum(conf) / len(conf), 4) if conf else None, words))
    return out


def result_stats(result: dict) -> dict:
    """Counts and confidence of a CU result, for the log. No text of the document is included."""
    contents = result.get("contents") or []
    c = next((x for x in contents if x.get("kind", "document") == "document"), contents[0] if contents else {})
    pages = c.get("pages") or []
    conf = [w["confidence"] for p in pages for w in p.get("words") or [] if w.get("confidence") is not None]
    return {
        "pages": len(pages), "words": sum(len(p.get("words") or []) for p in pages), "lines": sum(len(p.get("lines") or []) for p in pages),
        "tables": len(c.get("tables") or []), "sections": len(c.get("sections") or []), "figures": len(c.get("figures") or []),
        "markdown_chars": len(c.get("markdown") or ""),
        "confidence_mean": round(sum(conf) / len(conf), 4) if conf else None, "confidence_min": round(min(conf), 4) if conf else None,
        "service_warnings": result.get("warnings") or [],
    }


def _error_details(e):
    """(http status, service error code, request id) of an Azure error, whichever of them it carries."""
    resp = getattr(e, "response", None)
    status = getattr(e, "status_code", None) or getattr(resp, "status_code", None)
    code = getattr(getattr(e, "error", None), "code", None)
    headers = getattr(resp, "headers", None) or {}
    request_id = next((headers.get(h) for h in ("x-ms-request-id", "apim-request-id", "x-request-id") if headers.get(h)), None)
    return status, code, request_id


# ---- the engine ---------------------------------------------------------------------------------------
class ContentUnderstandingEngine:
    name = "cu"

    def __init__(self, endpoint: str, key: str, analyzer: str = DEFAULT_ANALYZER, api_version: str = DEFAULT_API_VERSION,
                 timeout_s: int = 600, analyze_fn: Optional[Callable] = None):
        self.endpoint, self.analyzer, self.api_version, self.timeout_s = endpoint, analyzer, api_version, timeout_s
        self._key = key
        self._analyze_fn = analyze_fn        # tests (or another transport) can replace the network call: fn(path) -> result dict

    @classmethod
    def from_env(cls, env) -> Optional["ContentUnderstandingEngine"]:
        endpoint = (env.get("AZURE_CU_ENDPOINT") or "").strip()
        key = (env.get("AZURE_CU_KEY") or env.get("CONTENT_UNDERSTANDING_KEY") or "").strip()
        if not (endpoint and key):
            return None
        return cls(endpoint, key, (env.get("AZURE_CU_ANALYZER") or DEFAULT_ANALYZER).strip(),
                   (env.get("AZURE_CU_API_VERSION") or DEFAULT_API_VERSION).strip(), int(env.get("AZURE_CU_TIMEOUT_S") or 600))

    # -- network -----
    def _call_service(self, path: Path):
        """The actual call. Returns (result dict, info dict with whatever the service told us: operation id, usage, timings)."""
        if self._analyze_fn:
            return self._analyze_fn(path), {}
        try:
            from azure.ai.contentunderstanding import ContentUnderstandingClient
            from azure.core.credentials import AzureKeyCredential
        except ImportError as e:
            raise EngineError("Content Understanding needs the package azure-ai-contentunderstanding "
                              "(pip install --pre azure-ai-contentunderstanding)") from e
        client = ContentUnderstandingClient(endpoint=self.endpoint, credential=AzureKeyCredential(self._key), api_version=self.api_version)
        t0 = time.time()
        poller = client.begin_analyze_binary(analyzer_id=self.analyzer, binary_input=Path(path).read_bytes())
        info = {"submit_s": round(time.time() - t0, 2), "operation_id": getattr(poller, "operation_id", None)}
        log.info("cu analyze submitted in %.1fs operation=%s; waiting for the result (timeout %ss)", info["submit_s"], info["operation_id"], self.timeout_s)
        result = poller.result(timeout=self.timeout_s).as_dict()
        try:
            info["usage"] = poller.usage                   # what the service says it billed, when it reports it
        except Exception:
            pass
        return result, info

    def _analyze(self, path: Path) -> dict:
        """One service call, logged: INFO for start, submitted and done (page, word and table counts, usage); ERROR with status, code and request id."""
        size = Path(path).stat().st_size
        log.info("cu analyze start: file=%r size=%.2f MB analyzer=%s api=%s host=%s", Path(path).name, size / 1048576, self.analyzer, self.api_version,
                 urlparse(self.endpoint).netloc)
        t0 = time.time()
        try:
            result, info = self._call_service(Path(path))
        except Exception as e:                           # Azure errors carry a readable message and never the key
            status, code, request_id = _error_details(e)
            msg = str(e) if isinstance(e, EngineError) else f"Content Understanding failed ({type(e).__name__}): {str(e)[:300]}"
            log.error("cu analyze FAILED after %.1fs: %s http_status=%s code=%s request_id=%s file=%r", time.time() - t0, msg, status, code, request_id, Path(path).name)
            log.debug("cu analyze failure detail", exc_info=True)
            raise (e if isinstance(e, EngineError) else EngineError(msg)) from (None if isinstance(e, EngineError) else e)
        stats = result_stats(result)
        log.info("cu analyze done in %.1fs: pages=%s words=%s lines=%s tables=%s sections=%s markdown_chars=%s confidence mean=%s min=%s operation=%s usage=%s",
                 time.time() - t0, stats["pages"], stats["words"], stats["lines"], stats["tables"], stats["sections"], stats["markdown_chars"],
                 stats["confidence_mean"], stats["confidence_min"], info.get("operation_id"), info.get("usage"))
        for w in stats["service_warnings"]:
            log.warning("cu analyze service warning: %s", str(w)[:300])
        return result

    # -- cache -----
    def _cache_file(self, cache_dir) -> Optional[Path]:
        return Path(cache_dir) / f"cu_{re.sub(r'[^A-Za-z0-9_.-]', '_', self.analyzer)}.json" if cache_dir else None

    def raw(self, path: Path, cache_dir: Optional[Path] = None) -> dict:
        """CU's raw result for this file: from the cache folder if it is there, otherwise from the service (then cached)."""
        f = self._cache_file(cache_dir)
        if f and f.is_file():
            try:
                result = json.loads(f.read_text(encoding="utf-8"))
                log.info("cu cache hit: %s (%.0f KB); no service call for %r", f.name, f.stat().st_size / 1024, Path(path).name)
                return result
            except ValueError:
                log.warning("cu cache file %s is damaged; analysing %r again", f, Path(path).name)
        elif f:
            log.info("cu cache miss for %r: calling the service", Path(path).name)
        result = self._analyze(Path(path))
        if f:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            log.info("cu result cached: %s (%.0f KB)", f, f.stat().st_size / 1024)
        return result

    def cached_pages(self, path: Path, cache_dir: Optional[Path], with_words: bool = True) -> Optional[list]:
        """Pages (with word boxes) from the cached raw result ONLY. Never calls the service; None when there is no usable cache.
        This is what the document viewer uses to outline evidence on scanned pages."""
        f = self._cache_file(cache_dir)
        if not (f and f.is_file()):
            return None
        try:
            return pages_from_result(json.loads(f.read_text(encoding="utf-8")), with_words)
        except (ValueError, EngineError):
            return None

    def parse(self, path: Path, cache_dir: Optional[Path] = None, with_words: bool = False) -> list:
        return pages_from_result(self.raw(path, cache_dir), with_words)
