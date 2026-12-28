"""The contract every layout / OCR engine follows. To add an engine (Azure Document Intelligence, Mistral OCR, Tesseract, ...):
write a class with `name` and `parse(path, cache_dir) -> list[Page]`, give it a `from_env(env)` classmethod that returns None when it is
not configured, and register it in engines/__init__.py. Nothing else in the app changes."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol


class EngineError(Exception):
    """The engine could not read the file. The message is safe to show to the user (it never contains keys)."""


@dataclass
class Word:
    text: str
    box: tuple          # (x0, y0, x1, y1) as fractions of the page, 0..1, origin at the top left: ready for a highlight overlay


@dataclass
class Page:
    number: int                       # 1-based
    text: str                         # what the agent will search and read (Markdown, tables as pipe rows)
    width: Optional[float] = None     # page size in `unit` (inch for PDF)
    height: Optional[float] = None
    unit: str = ""
    confidence: Optional[float] = None            # mean word confidence, when the engine reports it
    words: list = field(default_factory=list)     # [Word]; filled only when asked for (it is large)


class Engine(Protocol):
    name: str

    def parse(self, path: Path, cache_dir: Optional[Path] = None) -> list:
        """Read the whole file and return one Page per page. cache_dir: a folder the engine may keep its raw result in,
        so a restart does not pay for the same file twice. Raise EngineError when it cannot be read."""
        ...
