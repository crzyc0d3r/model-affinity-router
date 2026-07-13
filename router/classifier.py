"""Stage B - Router model.

A production router uses a small dedicated model (e.g. a ~1.5B parameter
model such as Arch-Router - see README) to read the prompt, infer the
domain and action of the request, and match it against candidate models.
The model has to be tiny, because a routing decision that costs as much
as the call it's routing saves nothing.

This module simulates that classification with cheap keyword/heuristic
scoring so the whole pipeline runs with zero external dependencies or
model weights, while keeping the same interface a real router model would
expose: read a prompt, return a task type + required capability tier.
"""

from dataclasses import dataclass, field
from typing import List

TIERS = ("cheap", "mid", "frontier")

_HARD_SIGNALS = [
    "refactor", "architecture", "prove", "derive", "debug",
    "optimize", "design a system", "root cause", "multi-step",
]
_MEDIUM_SIGNALS = [
    "summarize", "compare", "analyze", "classify", "extract",
]


@dataclass
class ClassificationResult:
    task_type: str
    required_tier: str
    confidence: float
    signals: List[str] = field(default_factory=list)


def classify(prompt: str) -> ClassificationResult:
    text = prompt.lower()
    hits_hard = [s for s in _HARD_SIGNALS if s in text]
    hits_medium = [s for s in _MEDIUM_SIGNALS if s in text]

    # Prompt length is a cheap proxy for task complexity - the same kind
    # of surface feature a tiny router model would pick up on.
    length_bonus = min(len(prompt) / 4000, 1.0)

    if hits_hard or length_bonus > 0.75:
        tier = "frontier"
        confidence = min(0.6 + 0.1 * len(hits_hard) + 0.2 * length_bonus, 0.99)
        task_type = "complex_reasoning"
        signals = hits_hard
    elif hits_medium or length_bonus > 0.35:
        tier = "mid"
        confidence = min(0.5 + 0.1 * len(hits_medium) + 0.2 * length_bonus, 0.95)
        task_type = "analysis"
        signals = hits_medium
    else:
        tier = "cheap"
        confidence = 0.8
        task_type = "simple_qa"
        signals = []

    return ClassificationResult(
        task_type=task_type,
        required_tier=tier,
        confidence=round(confidence, 2),
        signals=signals,
    )
