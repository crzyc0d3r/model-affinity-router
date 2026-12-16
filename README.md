# Model affinity for LLM routing

Compare per-request model routing with session affinity. A cheaper model can cost more on a long conversation if switching requires a fresh read of the full history.

## When model switching increases cost

A simple router looks like this: put a classifier in front of the agent,
send "easy" prompts to a cheap model, send "hard" prompts to an expensive
one. It looks correct, and the router genuinely does send the right
fraction of calls to the cheap model. But the bill often doesn't move.

The reason is that an agent task is a chain of LLM calls (plan, use a
tool, analyze, use another tool, respond), and each call resends the
accumulated context. Inference providers discount that repeated context
heavily *if it hits a warm cache* - but the cache is keyed per model. The
instant the router sends a call to a different model than the previous
call in the same task, that model has never seen the context before, so
it's a full-price cold write. A cache-hot expensive model can end up
cheaper than a cache-cold cheap one.

The fix is to stop routing per call and start routing per task: make one
routing decision at the start of a task, pin the chosen model to that
task's session ID, and keep every subsequent call in the task on that
same model. Only reset the pin when the task itself changes. This project
implements that as a four-stage pipeline and includes a runnable
side-by-side cost simulation of "naive" vs. "affinity" routing so the
effect is visible in dollar terms, not just in theory.

This is a simulation built to illustrate the mechanism end-to-end with
plain Python and no external services - it does not call any real LLM
APIs, and its prices are illustrative constants (see `models_catalog.yaml`),
not live vendor pricing.

## The four-stage pipeline

![Model affinity for LLM routing · Architecture and data flow](docs/architecture.svg)

Each stage maps directly to a module:

1. **Guardrail filter** (`router/guardrail.py`) - screens the prompt for
   obvious jailbreak / unsafe patterns before anything else happens.
   Every call is expected to be logged from this point, allowed or not.
2. **Router model** (`router/classifier.py`) - a stand-in for a small,
   dedicated routing model. Real systems use a purpose-trained model for
   this (see "Related work" below); this project uses cheap heuristics
   so the whole thing runs with zero external dependencies or weights.
   It has to be tiny either way - a routing decision that costs as much
   as the call it's routing saves nothing.
3. **Selection policy** (`router/policy.py`) - picks the cheapest catalog
   model that satisfies the required capability tier, and keeps the
   runner-up on standby as a fallback.
4. **Model affinity** (`router/affinity.py`) - pins the winning model to
   the session ID so every later call in the same task reuses it without
   re-running stages B/C.

`router/cache_sim.py` and `router/costing.py` model the consequence of
those decisions: a call is billed at the cheap cached-read rate only if
the previous call in that session used the same model; any switch is a
full-price cache write.

## Code map

| Path                     | Responsibility                                                                 |
|---------------------------|--------------------------------------------------------------------------------|
| [`router/guardrail.py`](router/guardrail.py)     | Stage A - regex-based safety screen                                            |
| [`router/classifier.py`](router/classifier.py)    | Stage B - heuristic task-type / complexity classifier                          |
| [`router/policy.py`](router/policy.py)        | Stage C - cheapest-capable-model selection with fallback                       |
| [`router/affinity.py`](router/affinity.py)      | Stage D - session-id -> pinned-model table                                     |
| [`router/cache_sim.py`](router/cache_sim.py)     | Tracks whether consecutive calls in a session share a model (warm vs. cold)     |
| [`router/costing.py`](router/costing.py)       | Prices a single call given cache warmth and a model's rates                    |
| [`router/pipeline.py`](router/pipeline.py)      | `Router` class - wires stages A-D together into `route_request()`              |
| [`models_catalog.yaml`](models_catalog.yaml)     | Candidate models with tier + pricing (edit this to add/change models)          |
| [`simulate.py`](simulate.py)             | Runs a 6-step agent task through both strategies and prints a cost comparison  |
| [`tests/test_pipeline.py`](tests/test_pipeline.py)  | Guardrail, policy, affinity, and cache-warmth behavior checks                  |

## Running it

```bash
pip install -r requirements.txt

# Compare naive per-call routing against model-affinity routing on a
# synthetic 6-step agent task:
python simulate.py

# Run the test suite:
pytest tests/ -v
```

`simulate.py` prints a per-step breakdown for both strategies (which
model served each step, whether the cache was warm, and the cost) and a
total savings percentage. Edit `TASK_STEPS` in `simulate.py` or the
models/prices in `models_catalog.yaml` to try other scenarios.

## Related work

This project is an independent, from-scratch simulation of the routing
pattern implemented for real by [Plano](https://github.com/katanemo/plano),
an open-source proxy that runs locally between an agent and its model
providers, with the four stages above defined declaratively in one YAML
config. Plano's router model stage is served by
[Arch-Router-1.5B](https://huggingface.co/katanemo/Arch-Router-1.5B), a
small model trained on human preference data for routing decisions. If
you want a drop-in proxy instead of a simulation to learn from, start
there.
