"""Layout / OCR engines. Pick one with OCR_ENGINE (default: cu). An engine that is not configured returns None and the app
falls back to the local parsers, so nothing breaks when the keys are missing."""
import os
from typing import Optional

from . import cu
from .base import Engine, EngineError, Page, Word

# name -> factory(env) -> Engine | None.   Add new engines here.
ENGINES = {
    "cu": cu.ContentUnderstandingEngine.from_env,
}

OFF = {"", "none", "off", "false", "0"}


def build_engine(name: Optional[str] = None, env=None) -> Optional[Engine]:
    env = os.environ if env is None else env
    chosen = (name if name is not None else env.get("OCR_ENGINE", "cu")).strip().lower()
    if chosen in OFF:
        return None
    if chosen not in ENGINES:
        raise ValueError(f"unknown OCR_ENGINE {chosen!r}; available: {sorted(ENGINES)} (or 'none')")
    return ENGINES[chosen](env)


__all__ = ["ENGINES", "Engine", "EngineError", "Page", "Word", "build_engine"]
