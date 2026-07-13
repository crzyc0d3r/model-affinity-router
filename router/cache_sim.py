"""Simulated per-session KV-cache warmth.

Stand-in for the real inference-provider KV cache: a call is served warm
(discounted) only if the immediately preceding call in the same session
used the *same* model. Prompt caching is model-specific, so switching
models resets the cache to cold - this is the mechanic that makes naive,
per-call routing fail to save money even when it picks a cheaper model.
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class SessionCache:
    _last_model: Dict[str, str] = None

    def __post_init__(self):
        if self._last_model is None:
            self._last_model = {}

    def touch(self, session_id: str, model_name: str) -> bool:
        """Record a call against (session, model). Returns True if this
        call reused the same model as the previous call in this session
        (a warm cache read), False if it's a cold write (first call, or
        the model changed since the last call)."""
        last: Optional[str] = self._last_model.get(session_id)
        warm = last == model_name
        self._last_model[session_id] = model_name
        return warm
