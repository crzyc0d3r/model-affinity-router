"""Stage C - Selection policy.

A cost policy picks the winner from the candidate models that satisfy the
required capability tier, preferring the cheapest (or, with a different
policy, the fastest). Prices are read from the model catalog, so the
choice adapts automatically when catalog prices change. The runner-up
stays on standby as the fallback if the winner fails.
"""

from dataclasses import dataclass
from typing import List, Optional

TIER_RANK = {"cheap": 0, "mid": 1, "frontier": 2}


@dataclass
class ModelSpec:
    name: str
    tier: str
    input_price_per_mtok: float
    output_price_per_mtok: float
    cache_read_multiplier: float
    cache_write_multiplier: float


@dataclass
class SelectionResult:
    winner: ModelSpec
    fallback: Optional[ModelSpec]
    candidates_considered: List[str]


def select(models: List[ModelSpec], required_tier: str, optimize_for: str = "cost") -> SelectionResult:
    """Pick a winner + fallback from the models capable of `required_tier`."""
    min_rank = TIER_RANK[required_tier]
    capable = [m for m in models if TIER_RANK[m.tier] >= min_rank]
    if not capable:
        # Nothing meets the bar - fall back to the highest-tier model available.
        capable = sorted(models, key=lambda m: TIER_RANK[m.tier], reverse=True)[:1]

    if optimize_for == "cost":
        ranked = sorted(capable, key=lambda m: m.input_price_per_mtok)
    else:  # "fastest" placeholder policy - cheaper/smaller tiers assumed fastest
        ranked = sorted(capable, key=lambda m: TIER_RANK[m.tier])

    winner = ranked[0]
    fallback = ranked[1] if len(ranked) > 1 else None
    return SelectionResult(
        winner=winner,
        fallback=fallback,
        candidates_considered=[m.name for m in capable],
    )
