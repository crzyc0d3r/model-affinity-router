"""Stage D - Model affinity.

After selection, the winning model gets pinned to the session ID. Every
later call in the task goes to it, so the cache never resets and the
context never splits. When the task changes, the pin resets, and routing
starts fresh.
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class Pin:
    session_id: str
    model_name: str


class AffinityTable:
    """In-memory session_id -> pinned model map."""

    def __init__(self) -> None:
        self._pins: Dict[str, str] = {}

    def get(self, session_id: str) -> Optional[str]:
        return self._pins.get(session_id)

    def pin(self, session_id: str, model_name: str) -> Pin:
        self._pins[session_id] = model_name
        return Pin(session_id=session_id, model_name=model_name)

    def reset(self, session_id: str) -> None:
        """Called when the task changes / a new session starts."""
        self._pins.pop(session_id, None)
