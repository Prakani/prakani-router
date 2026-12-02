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

# Prakani Router 1.0

An open LLM router: for each query it picks which model of a fixed pool answers, trading accuracy against cost.

| Benchmark | Accuracy | Cost per 1K queries | Score | Robustness |
|---|---|---|---|---|
| [RouterArena](https://github.com/RouteWorks/RouterArena) `full` (8,400 queries) | 81.28% | $0.737 (router calls included) | 77.37 | 76.19 |

## How it routes

1. Queries with lettered options go first to `typesafe/jev-1.14` (OpenRouter Decisions API); if its top probability
   is ≥ 0.85, its choice is the answer.
2. Otherwise the router predicts, for each pool model, the probability that it answers correctly, as the mean of
   - this LoRA fine-tune of [vllm-sr/d3-mini](https://huggingface.co/vllm-sr/d3-mini) (one yes/no question per
     model: "Will the language model X answer this query correctly?"), and
   - ridge regressions on [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) embeddings,

   plus each model's cost (embedding ridges), and picks the model with the highest P(correct) − 45 × predicted cost.

Pool: `deepseek/deepseek-v4-flash`, `google/gemma-4-31b-it`, `deepseek/deepseek-v4.1-flash`, `google/gemini-3.8-flash`.

## Files

| File | Contents |
|---|---|
| `adapter.safetensors` | LoRA weights (r 16, alpha 32, every projection of the text backbone) and the trained 255-way readout |
| `ridges.safetensors` | Score and cost ridges per model (`score_coef_k`, `score_icpt_k`, `cost_coef_k`, `cost_icpt_k`; k in the order of `arms`) |
| `router.json` | Pool order, prompts, inference settings and the routing rule |

Usage, with the code from [github.com/Prakani/prakani-router](https://github.com/Prakani/prakani-router):

```python
from predict import ArmScorer                        # router/predict.py
scorer = ArmScorer("path/to/vllm-sr/d3-mini", "path/to/prakani-router-1.0")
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
  title        = {Prakani Router 1.0},
  author       = {Mariapan, Vijay},
  organization = {artelligence.ai},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Prakani-Harness/prakani-router-1.0}}
}
```
