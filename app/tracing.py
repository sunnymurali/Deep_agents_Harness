"""Langfuse tracing. Optional: on when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set and the server answers,
otherwise every method here quietly does nothing. Works with the Langfuse Python SDK 3.x and newer."""
import os
from contextlib import nullcontext


class Tracing:
    def __init__(self):
        self.enabled = False
        self._propagate = None
        if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")) or os.getenv("LANGFUSE_TRACING", "true").lower() == "false":
            print("langfuse: off (no keys)")
            return
        os.environ.setdefault("LANGFUSE_HOST", os.getenv("LANGFUSE_BASE_URL", "http://localhost:3000"))   # older SDKs read HOST
        try:
            from langfuse import get_client, observe
            from langfuse.langchain import CallbackHandler
            if not get_client().auth_check():
                raise RuntimeError("auth_check failed (wrong keys?)")
            try:
                from langfuse import propagate_attributes                 # newer SDKs
            except ImportError:
                propagate_attributes = None                               # older SDKs (3.x): update_current_trace is used instead
        except Exception as e:
            print(f"langfuse: OFF ({type(e).__name__}: {str(e)[:150]}) - is the port-forward running?")
            return
        self._get_client, self._observe, self._handler_cls, self._propagate = get_client, observe, CallbackHandler, propagate_attributes
        self.enabled = True
        print("langfuse: on ->", os.getenv("LANGFUSE_BASE_URL", "http://localhost:3000"))

    def wrap(self, name, fn):
        """One trace per call of fn. The function's arguments are not sent to Langfuse."""
        return self._observe(name=name, capture_input=False)(fn) if self.enabled else fn

    def handler(self):
        """LangChain callback handler that nests every model and tool call under the current trace."""
        return self._handler_cls() if self.enabled else None

    def attrs(self, **attrs):
        """Context manager that puts tags, metadata and session_id on the current trace. Call inside a wrapped function."""
        if not self.enabled:
            return nullcontext()
        if self._propagate is None:
            self._get_client().update_current_trace(**attrs)              # older SDK
            return nullcontext()
        return self._propagate(**attrs)

    def set_input(self, value):
        if self.enabled:
            self._get_client().update_current_span(input=value)

    def trace_id(self):
        return self._get_client().get_current_trace_id() if self.enabled else None

    def score(self, name, value, comment=""):
        if self.enabled:
            try:
                self._get_client().score_current_trace(name=name, value=value, comment=comment[:300])
            except Exception:
                pass

    def flush(self):
        if self.enabled:
            self._get_client().flush()
