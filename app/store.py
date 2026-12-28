"""Uploaded documents: files on disk under data/uploads/<id>/, parsed Documents in memory."""
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .ingest import Document, ingest


class SqlBox:
    """The DuckDB database of one document: its tables only, no file access, one query at a time."""
    def __init__(self, doc: Document):
        import duckdb
        self._lock = threading.Lock()
        self._con = duckdb.connect()
        for name, df in doc.tables.items():
            self._con.register(name, df)
        self._con.execute("SET enable_external_access=false")
        self._con.execute("SET lock_configuration=true")           # the SQL cannot switch file access back on

    def query_df(self, sql):
        with self._lock:
            return self._con.execute(sql).df()


@dataclass
class Entry:
    id: str
    name: str
    size: int
    doc: Document
    sql: SqlBox | None
    uploaded_at: float = field(default_factory=time.time)


def safe_name(name: str) -> str:
    n = re.sub(r"[^\w.\- ]", "_", Path(name or "upload").name).strip(" .") or "upload"
    return n[:120]


class DocStore:
    def __init__(self, data_dir: Path, max_mb: int = 100, engine=None, ocr_mode: str = "auto"):
        self.root = Path(data_dir) / "uploads"
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_mb * 1024 * 1024
        self.engine = engine            # optional OCR / layout engine (app/engines); None = local parsers only
        self.ocr_mode = ocr_mode        # off | auto | always
        self._docs: dict[str, Entry] = {}
        self._lock = threading.Lock()

    def _build(self, doc_id: str, path: Path, uploaded_at: float | None = None) -> Entry:
        # the engine's raw result is kept in <upload folder>/cache/, so a restart re-reads it instead of paying again
        doc = ingest(path, engine=self.engine, mode=self.ocr_mode, cache_dir=path.parent / "cache")
        e = Entry(doc_id, path.name, path.stat().st_size, doc, SqlBox(doc) if doc.tables else None)
        if uploaded_at:
            e.uploaded_at = uploaded_at
        return e

    def add(self, filename: str, read_chunk) -> Entry:
        """Save an upload and ingest it. `read_chunk(n)` returns the next bytes (b'' at the end). Raises ValueError (bad file)
        or OverflowError (too big); the saved file is removed again on failure."""
        doc_id = uuid.uuid4().hex[:12]
        folder = self.root / doc_id
        folder.mkdir(parents=True)
        path = folder / safe_name(filename)
        try:
            total = 0
            with open(path, "wb") as f:
                while chunk := read_chunk(1024 * 1024):
                    total += len(chunk)
                    if total > self.max_bytes:
                        raise OverflowError(f"file is larger than {self.max_bytes // (1024 * 1024)} MB")
                    f.write(chunk)
            entry = self._build(doc_id, path)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        with self._lock:
            self._docs[doc_id] = entry
        return entry

    def get(self, doc_id: str) -> Entry | None:
        return self._docs.get(doc_id)

    def list(self) -> list[Entry]:
        return sorted(self._docs.values(), key=lambda e: e.uploaded_at, reverse=True)

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            e = self._docs.pop(doc_id, None)
        if e is None:
            return False
        shutil.rmtree(self.root / doc_id, ignore_errors=True)
        return True

    def load_existing(self) -> int:
        """Re-ingest files left in data/uploads from an earlier run (the server keeps parsed documents in memory only)."""
        n = 0
        for folder in sorted(self.root.iterdir()) if self.root.exists() else []:
            files = [p for p in folder.iterdir() if p.is_file()] if folder.is_dir() else []
            if len(files) != 1:
                continue
            try:
                self._docs[folder.name] = self._build(folder.name, files[0], files[0].stat().st_mtime)
                n += 1
            except Exception as e:
                print(f"skipping {files[0].name}: {e}")
        return n
