"""Logging: one `app` logger writing to the console and to a rotating file (logs/app.log).

LOG_LEVEL (default INFO): INFO logs every request, upload, model call, tool call (name and arguments) and result summary.
DEBUG also logs the full tool results and the model's intermediate text, which can contain document content.
LOG_FILE (default ./logs/app.log), LOG_MAX_MB (default 10, 5 files kept).
Secrets (API keys) are never logged.
"""
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FMT = "%(asctime)s %(levelname)-7s %(name)s %(message)s"
_done = False


def setup_logging() -> logging.Logger:
    global _done
    log = logging.getLogger("app")
    if _done:
        return log
    level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    log.setLevel(level)
    log.propagate = False
    fmt = logging.Formatter(FMT)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    log.addHandler(console)
    path = Path(os.getenv("LOG_FILE", str(ROOT / "logs" / "app.log")))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(path, maxBytes=int(float(os.getenv("LOG_MAX_MB", "10")) * 1024 * 1024), backupCount=5, encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
        log.info("logging to %s (level %s)", path, logging.getLevelName(level))
    except OSError as e:
        log.warning("could not open log file %s: %s (console only)", path, e)
    _done = True
    return log


def clip(v, n=300) -> str:
    s = v if isinstance(v, str) else repr(v)
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + f"... [{len(s) - n} more chars]"
