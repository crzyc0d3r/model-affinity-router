"""Stage orchestration: Guardrail -> Router model -> Selection policy -> Model affinity.

`Router.route_request()` is the single entry point a caller uses per LLM
call. It runs stage A unconditionally, then either reuses the pinned
model for this session (model affinity) or runs stages B and C fresh and
pins the result, depending on `use_affinity`.

Set `use_affinity=False` to reproduce "naive" routing, which re-classifies
and re-selects on every single call, ignoring any previous pin. That's
the behavior that looks correct in isolation but quietly destroys the
prompt cache across a multi-call task - see simulate.py.
"""

from dataclasses import dataclass
from typing import List, Optional

from .affinity import AffinityTable
from .cache_sim import SessionCache
from .classifier import classify
from .guardrail import check as guardrail_check
from .policy import ModelSpec, select


class BlockedByGuardrailError(Exception):
    pass


@dataclass
class RoutingDecision:
    session_id: str
    model_name: str
    task_type: str
    required_tier: str
    reused_pin: bool
    cache_warm: bool
    fallback_model: Optional[str]


class Router:
    """Ties the four pipeline stages together and keeps affinity/cache
    state across calls, so a single Router instance can be reused across
    a whole simulated task or session."""

    def __init__(self, models: List[ModelSpec], optimize_for: str = "cost"):
        self.models = models
        self.optimize_for = optimize_for
        self.affinity = AffinityTable()
        self.cache = SessionCache()

    def route_request(
        self,
        session_id: str,
        prompt: str,
        new_task: bool = False,
        use_affinity: bool = True,
    ) -> RoutingDecision:
        if new_task:
            self.affinity.reset(session_id)

        # Stage A - guardrail filter (always runs, regardless of routing strategy).
        guardrail_result = guardrail_check(prompt)
        if not guardrail_result.allowed:
            raise BlockedByGuardrailError(guardrail_result.reason)

        # Stage B - router model (always runs, at minimum for logging/metrics;
        # its tier output is only used for selection when there's no active pin).
        classification = classify(prompt)

        pinned = self.affinity.get(session_id) if use_affinity else None

        if pinned is not None:
            # Stage D already decided for this task - skip stage C entirely.
            model_name = pinned
            fallback_name = None
            reused_pin = True
        else:
            # Stage C - selection policy.
            selection = select(self.models, classification.required_tier, self.optimize_for)
            model_name = selection.winner.name
            fallback_name = selection.fallback.name if selection.fallback else None
            reused_pin = False
            if use_affinity:
                # Stage D - pin the winner to this session for future calls.
                self.affinity.pin(session_id, model_name)

        cache_warm = self.cache.touch(session_id, model_name)

        return RoutingDecision(
            session_id=session_id,
            model_name=model_name,
            task_type=classification.task_type,
            required_tier=classification.required_tier,
            reused_pin=reused_pin,
            cache_warm=cache_warm,
            fallback_model=fallback_name,
        )
