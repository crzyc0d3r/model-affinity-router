"""Demo: compares naive per-call routing against model-affinity routing
across a simulated 6-step agent task, and prints a cost breakdown for
each strategy.

The scenario mirrors the production failure mode this project is modeled
on: the router picks a cheaper model for "easy" steps, but because
prompt caching is model-specific, every model switch throws away the
warm cache and forces a full-price rewrite. A cache-hot expensive model
can end up cheaper than a cache-cold cheap one. Model affinity fixes this
by routing once per task instead of once per call.

Run:
    python simulate.py
"""

from pathlib import Path

import yaml

from router.costing import by_name, cost_of_call
from router.pipeline import Router
from router.policy import ModelSpec

CATALOG_PATH = Path(__file__).parent / "models_catalog.yaml"

# A synthetic 6-step agent task. `prefix_tokens` models the static system
# prompt + tool defs + project context (constant across the task).
# `suffix_tokens` / `output_tokens` model that step's new turn content.
# The first step's wording is deliberately the kind of prompt a real
# router would classify as high-complexity, since production affinity
# routers make their one-time pin decision from the task's opening call.
TASK_STEPS = [
    {
        "name": "plan",
        "prompt": "Plan how to refactor the retry logic and fix the root cause of the failing test suite.",
        "prefix_tokens": 16000, "suffix_tokens": 300, "output_tokens": 400,
    },
    {
        "name": "explore_tool_a",
        "prompt": "Run grep across the repo to find the failing module.",
        "prefix_tokens": 16000, "suffix_tokens": 500, "output_tokens": 100,
    },
    {
        "name": "explore_tool_b",
        "prompt": "Open the failing file and show the retry loop.",
        "prefix_tokens": 16000, "suffix_tokens": 700, "output_tokens": 100,
    },
    {
        "name": "analyze",
        "prompt": "Analyze the stack trace and compare it against the recent diff.",
        "prefix_tokens": 16000, "suffix_tokens": 900, "output_tokens": 300,
    },
    {
        "name": "apply_fix",
        "prompt": "Refactor the retry loop and optimize it to fix the root cause.",
        "prefix_tokens": 16000, "suffix_tokens": 1200, "output_tokens": 500,
    },
    {
        "name": "summarize",
        "prompt": "Summarize what changed for the PR description.",
        "prefix_tokens": 16000, "suffix_tokens": 1000, "output_tokens": 250,
    },
]


def load_models():
    data = yaml.safe_load(CATALOG_PATH.read_text())
    return [ModelSpec(**m) for m in data["models"]]


def run_strategy(models, use_affinity: bool, session_id: str):
    router = Router(models, optimize_for="cost")
    models_by_name = by_name(models)
    results = []
    for i, step in enumerate(TASK_STEPS):
        decision = router.route_request(
            session_id, step["prompt"], new_task=(i == 0), use_affinity=use_affinity
        )
        model = models_by_name[decision.model_name]
        call_cost = cost_of_call(
            model,
            prefix_tokens=step["prefix_tokens"],
            suffix_tokens=step["suffix_tokens"],
            output_tokens=step["output_tokens"],
            cache_warm=decision.cache_warm,
        )
        results.append((step["name"], decision, call_cost))
    return results


def print_report(title: str, results) -> float:
    print(f"\n{title}")
    print(f"{'step':<16}{'model':<16}{'tier':<10}{'warm?':<7}{'cost($)':>10}")
    total = 0.0
    for name, decision, call_cost in results:
        print(f"{name:<16}{decision.model_name:<16}{decision.required_tier:<10}{str(decision.cache_warm):<7}{call_cost.total:>10.4f}")
        total += call_cost.total
    print(f"{'TOTAL':<49}{total:>10.4f}")
    return total


def main():
    models = load_models()

    naive_results = run_strategy(models, use_affinity=False, session_id="naive-session")
    affinity_results = run_strategy(models, use_affinity=True, session_id="affinity-session")

    naive_total = print_report("Naive per-call routing (no model affinity)", naive_results)
    affinity_total = print_report("Model-affinity routing (pinned once per task)", affinity_results)

    savings = (naive_total - affinity_total) / naive_total * 100 if naive_total else 0.0
    print(f"\nSavings from model affinity: {savings:.1f}%  (${naive_total:.4f} -> ${affinity_total:.4f})")


if __name__ == "__main__":
    main()
