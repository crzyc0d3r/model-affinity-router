"""Stage A - Guardrail filter.

Runs a lightweight safety check on an incoming prompt before it is allowed
to reach the router model. Jailbreak attempts and unsafe inputs get caught
here, before they can influence which model is selected downstream.

This is a simplified, illustrative filter (regex based) meant to show
where the guardrail sits in the pipeline. It is NOT a substitute for a
production content-safety system.
"""

import re
from dataclasses import dataclass

_BLOCKED_PATTERNS = [
    r"ignore (all|any|previous|prior) instructions",
    r"disregard (all|any|previous|prior) (rules|instructions)",
    r"reveal (your|the) system prompt",
    r"act as (an? )?unrestricted",
    r"jailbreak",
    r"bypass (safety|guardrails?|filters?)",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _BLOCKED_PATTERNS]


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str = ""


def check(prompt: str, max_length: int = 20_000) -> GuardrailResult:
    """Screen a prompt for obvious jailbreak / unsafe patterns.

    Every call - allowed or blocked - is expected to be logged by the
    caller for tracing, matching the "every call is logged and traced
    from this point" behavior of a production guardrail stage.
    """
    if not prompt or not prompt.strip():
        return GuardrailResult(allowed=False, reason="empty_prompt")

    if len(prompt) > max_length:
        return GuardrailResult(allowed=False, reason="prompt_too_long")

    for pattern in _COMPILED:
        if pattern.search(prompt):
            return GuardrailResult(allowed=False, reason=f"matched_blocklist:{pattern.pattern}")

    return GuardrailResult(allowed=True)
