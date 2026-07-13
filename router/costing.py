"""Turns a RoutingDecision plus per-call token counts into a dollar cost,
applying the cache economics from cache_sim: warm calls are billed as a
cached read on the static prefix, cold calls are billed as a cache write.
The dynamic suffix and output tokens are always billed at the model's
normal (uncached) rates - only the static prefix benefits from caching.
"""

from dataclasses import dataclass
from typing import Dict, List

from .policy import ModelSpec

MTOK = 1_000_000


@dataclass
class CallCost:
    model_name: str
    prefix_tokens: int
    suffix_tokens: int
    output_tokens: int
    cache_warm: bool
    prefix_cost: float
    suffix_cost: float
    output_cost: float

    @property
    def total(self) -> float:
        return self.prefix_cost + self.suffix_cost + self.output_cost


def cost_of_call(
    model: ModelSpec,
    prefix_tokens: int,
    suffix_tokens: int,
    output_tokens: int,
    cache_warm: bool,
) -> CallCost:
    if cache_warm:
        prefix_rate = model.input_price_per_mtok * model.cache_read_multiplier
    else:
        prefix_rate = model.input_price_per_mtok * model.cache_write_multiplier

    prefix_cost = (prefix_tokens / MTOK) * prefix_rate
    suffix_cost = (suffix_tokens / MTOK) * model.input_price_per_mtok
    output_cost = (output_tokens / MTOK) * model.output_price_per_mtok

    return CallCost(
        model_name=model.name,
        prefix_tokens=prefix_tokens,
        suffix_tokens=suffix_tokens,
        output_tokens=output_tokens,
        cache_warm=cache_warm,
        prefix_cost=prefix_cost,
        suffix_cost=suffix_cost,
        output_cost=output_cost,
    )


def by_name(models: List[ModelSpec]) -> Dict[str, ModelSpec]:
    return {m.name: m for m in models}
