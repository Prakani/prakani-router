---
license: apache-2.0
base_model: vllm-sr/d3-mini
library_name: peft
tags:
  - llm-routing
  - router
  - lora
  - routerarena
---

# Prakani Router 1.2

An open LLM router: for each query it picks which model of a fixed pool answers, trading accuracy against cost.

| Benchmark | Accuracy | Cost per 1K queries | Score | Robustness |
|---|---|---|---|---|
| [RouterArena](https://github.com/RouteWorks/RouterArena) `full` (8,400 queries), 2026-12-08 prices | 81.36% | $0.617 (router calls included) | 77.76 | 79.29 |

RouterArena's own evaluation of the 1.2 submission ([#309](https://github.com/RouteWorks/RouterArena/pull/309)).
Prakani Router is **#1 among open-source routers and #3 overall** on the [RouterArena leaderboard](https://routeworks.github.io/leaderboard) (1.1: 77.68 at the
2026-12-08 prices); 1.2 replaces that row when #309 is merged.

| Open-source routers | All routers |
|---|---|
| ![RouterArena leaderboard, open-source routers: Prakani Router #1](https://huggingface.co/Prakani-Harness/prakani-router-1.2/resolve/main/assets/routerarena-open.png) | ![RouterArena leaderboard, all routers: Prakani Router #3](https://huggingface.co/Prakani-Harness/prakani-router-1.2/resolve/main/assets/routerarena-overall.png) |

## How it routes

1. Queries with lettered options, or with an explicit fixed answer set ("yes or no", "true or false", "one of: a, b,
   c"), go to `typesafe/jev-1.14` and `liquid/d1.3-ultra` (OpenRouter Decisions API). Their option probabilities
   are averaged; if the top averaged option is jev's own choice with mean probability ≥ 0.60, jev's choice is the answer.
2. Otherwise the router predicts, for each pool model, the probability that it answers correctly, as the mean of
   - this LoRA fine-tune of [vllm-sr/d3-mini](https://huggingface.co/vllm-sr/d3-mini) (one yes/no question per
     model: "Will the language model X answer this query correctly?"), and
   - ridge regressions on [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) embeddings,

   plus each model's cost (embedding ridges), and picks the model with the highest P(correct) − 50.1 × predicted cost (cost at the 2026-12-08 prices).

Pool: `deepseek/deepseek-v4-flash`, `google/gemma-4-31b-it`, `deepseek/deepseek-v4.1-flash`, `google/gemini-3.8-flash`.

Changes from [1.0](https://huggingface.co/Prakani-Harness/prakani-router-1.0): the cost ridges are refit at the
2026-12-08 prices and the cost weight is 50.1; step 1 adds `liquid/d1.3-ultra` and fixed-label queries. The adapter
and the score ridges are unchanged.

## Files

| File | Contents |
|---|---|
| `adapter.safetensors` | LoRA weights (r 16, alpha 32, every projection of the text backbone) and the trained 255-way readout |
| `ridges.safetensors` | Score and cost ridges per model (`score_coef_k`, `score_icpt_k`, `cost_coef_k`, `cost_icpt_k`; k in the order of `arms`) |
| `router.json` | Pool order, prompts, inference settings and the routing rule |

Usage, with the code from [github.com/Prakani/prakani-router](https://github.com/Prakani/prakani-router):

```python
from predict import ArmScorer                        # router/predict.py
scorer = ArmScorer("path/to/vllm-sr/d3-mini", "path/to/prakani-router-1.2")
p_correct = scorer.predict(["What is the capital of Australia?"])   # [n, 4], arms as in router.json
```

## Training data

5,587 items from public benchmarks (multiple choice, math, reading, short answer, translation, and a hard set from
Omni-MATH, MathArena, TheoremQA, SuperGPQA, BBEH and Lichess puzzles), each answered by every pool model and graded.
Items that exactly or nearly matched RouterArena prompts were removed. No RouterArena data was used to train, tune or
select anything; all choices were made on a validation split of our own data.

## Citation

```bibtex
@misc{mariapan2026prakanirouter,
  title        = {Prakani Router 1.2},
  author       = {Mariapan, Vijay},
  organization = {artelligence.ai},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Prakani-Harness/prakani-router-1.2}}
}
```
