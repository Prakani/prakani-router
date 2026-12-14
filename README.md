# Prakani Router

**Prakani Router 1.2** is an open LLM router from [Prakani Harness](https://github.com/Prakani). For each query it
picks which model of a fixed pool answers, trading accuracy against cost.

Weights: [Prakani-Harness/prakani-router-1.2](https://huggingface.co/Prakani-Harness/prakani-router-1.2) (the d3-mini
adapter, unchanged since 1.0, with 1.2's ridges and settings; 1.0 stays at
[prakani-router-1.0](https://huggingface.co/Prakani-Harness/prakani-router-1.0)).
1.2 is optimized for RouterArena's 2026-12-08 price table: the cost estimates and the cost weight were re-fitted at
the new prices, and step 1 also takes fixed-label questions. Submission:
[RouterArena #309](https://github.com/RouteWorks/RouterArena/pull/309).
Leaderboard: [RouterArena](https://github.com/RouteWorks/RouterArena).

## Result

On the [RouterArena leaderboard](https://routeworks.github.io/leaderboard) (re-priced at 2026-12-08), Prakani Router
is **#1 among open-source routers and #3 overall**. 1.2 is submitted in [#309](https://github.com/RouteWorks/RouterArena/pull/309) and replaces
1.1's row when merged.

| Open-source routers | All routers |
|---|---|
| ![RouterArena leaderboard, open-source routers: Prakani Router #1](assets/routerarena-open.png) | ![RouterArena leaderboard, all routers: Prakani Router #3](assets/routerarena-overall.png) |

RouterArena `full` (8,400 queries), every routing call counted in `router_usage`:

| version | accuracy | cost per 1K queries | RouterArena score | robustness |
|---|---|---|---|---|
| **1.2** (RouterArena evaluation on #309, 2026-12-08 prices) | 81.36% | $0.617 (answers $0.520, router calls $0.097) | **77.76** | 79.29 |
| 1.1 (leaderboard, re-priced at 2026-12-08) | 81.38% | $0.650 | 77.68 | 81.19 |
| 1.1 (local evaluator, 2026-11-16 prices) | 81.39% | $0.649 (answers $0.551, router calls $0.099) | 77.69 | 81.19 |
| 1.0 (official evaluation) | 81.27% | $0.737 (answers $0.631, router calls $0.106) | 77.36 | 76.19 |

1.2 holds accuracy and cuts cost by 5% at the new prices. Our local run of 1.2 gave 81.40% / 77.80; the difference is
about 3 of 8,400 answers graded differently between runs.

## How it routes

1. **Multiple choice first.** If the query lists lettered options, or states an explicit fixed answer set ("yes or
   no", "true or false", "one of: a, b, c"; `submit/label_detect.py`, new in 1.2, the labels spelled as the query
   writes them), two decision models, typesafe/jev-1.14 and
   liquid/d1.3-ultra, are asked through OpenRouter's Decisions API which option is right (the query is the state, the
   options the criteria), and their option probabilities are averaged. If the top averaged option is jev's own choice
   with probability at least 0.60, jev's choice is the answer. Otherwise step 2 picks the model. Every decision call
   that does not answer is recorded in `router_usage`. jev answers 57% of the queries. (1.0 used jev alone with a 0.85
   threshold; the second model was chosen by a screen of seven decision models on our own data, `eval/decision_select.py`.)
2. **Learned router.** For each model of the pool it predicts the probability that the model answers the query
   correctly, as the mean of two predictors:
   - a LoRA fine-tune of [vllm-sr/d3-mini](https://huggingface.co/vllm-sr/d3-mini) (4.5B), one question per model
     ("Will the language model X answer this query correctly?"), trained with soft targets (the graded score);
   - ridge regressions on [embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) query embeddings.

   A second set of ridges predicts each model's cost. The router picks the model with the highest
   P(correct) − 50.1 × predicted cost (1.2: cost ridges re-fitted and the weight re-chosen on our validation split at
   the 2026-12-08 prices; 1.1 used 45).

Pool: deepseek/deepseek-v4-flash, google/gemma-4-31b-it, deepseek/deepseek-v4.1-flash, google/gemini-3.8-flash (and
jev-1.14 for confident multiple choice, with d1.3-ultra as a second vote). Answering settings: reasoning off for the DeepSeek and Gemma models;
gemini-3.8-flash does not allow reasoning off, so it runs with reasoning effort "minimal", and its reasoning tokens
are counted in its output tokens (and cost). The router's own models run locally and are priced by RouterArena's
local-model rule (`model_cost/local_pricing.yaml`).

## Data integrity

RouterArena is an evaluation-only dataset, and this router is built without it:

- **Training and calibration data come only from external public datasets**, in prompt formats of our own. No
  RouterArena query, label, prompt template or config (`config/eval_config/`) is used, including the public
  `sub_10` split. Other submissions' predictions and results were not used to train, tune or choose the pool.
- **Every training item is checked against RouterArena's prompts** (exact and near-duplicate overlap); overlapping
  items are dropped (`build/overlap.py`).
- **Every choice of pool, decision models, threshold, cost weight, checkpoint and router mix is made on a validation
  split of our own data** and confirmed on a held-out split. RouterArena is only scored; every scoring run is declared beforehand and
  logged, with negative results, in [docs/experiments.md](docs/experiments.md).
- **Routing depends on the query's content only**, never on which dataset it came from.
- **Self-audit of 1.0** (`eval/arena_audit.py`): on the public `sub_10` queries accuracy is 84.35% vs 80.95% on the rest
  (+3.4 points; +2.8 within the same source datasets). The router's model shares are nearly the same on both sides
  (jev 48.8% vs 47.3%, gemini 44.0% vs 46.0%), and jev and gemini are each more accurate on `sub_10`: `sub_10` is
  easier for the same models (as RouterArena notes), not routed differently.

Training data: 5,587 items (4,296 train, 559 val, 732 held-out) from public benchmarks (multiple choice, math,
reading, short answer, translation, and a hard set: Omni-MATH, MathArena, TheoremQA, SuperGPQA, BBEH, Lichess
puzzles), each answered by every pool model and graded by us. On our held-out items the full router scores 80.0
(RouterArena's formula, router cost included; 80.5 with 1.1's multiple-choice step), against 77.4 for our earlier
rule-based router.

## Layout

| Folder | Contents |
|---|---|
| `build/` | External item sets, overlap check against RouterArena prompts, train / val / held-out splits |
| `callers/` | Pool runner (OpenRouter), decision-model caller, graders, sandboxed code runner |
| `train/` | d3 LoRA fine-tune for per-model correctness |
| `router/` | `predict.py`: per-model P(correct) from a trained adapter, through d3's own inference |
| `eval/` | Held-out evaluation of the whole router, router choice with router cost counted, decision-model choice, self-audit |
| `submit/` | RouterArena: router class (`prakani_router.py`), routing decisions, router token counts, answers, `router_usage` |
| `lib/` | `resume.py`: crash-safe, resumable jsonl output used by every long job |
| `docs/` | `PLAN.md` (decisions and rules), `experiments.md` (log of every run and decision) |

`data/` (API caches, pool answers, built datasets) and `runs/` (checkpoints, outputs) are not in git.

## Reproduce the RouterArena run

Everything runs in Docker on the base image `ml-base:unsloth-trl0.22-transformers-main`, with this directory mounted
at `/workspace` and the RouterArena checkout at `/routerarena` (`docker-compose.yml`). These commands rebuild the run
from our local training data and checkpoints (`data/`, `runs/`, not in git) and the base models under `/models`.

```bash
cp .env.example .env   # OPENROUTER_API_KEY, GPU UUID
# routing decisions for every query (GPU), and the token count of every router call
docker compose run --rm gpu submit/route_arena.py --split full --out data/arena/decisions_full.jsonl
docker compose run --rm gpu submit/route_arena.py --split robustness --out data/arena/decisions_rob.jsonl
docker compose run --rm gpu submit/router_tokens.py --out data/arena/router_tokens.jsonl
cat data/arena/decisions_full.jsonl data/arena/decisions_rob.jsonl \
    > <RouterArena>/router_inference/cache/prakani_router_decisions.jsonl
cp submit/prakani_router.py <RouterArena>/router_inference/router/
# in RouterArena: both decision models on every lettered query (cached), then the prediction files
#   uv run python -m router_inference.router.prakani_router full --max-usd 0.2
#   uv run python -m router_inference.router.prakani_router robustness --max-usd 0.1
#   uv run python router_inference/generate_prediction_file.py prakani-router full
#   uv run python router_inference/generate_prediction_file.py prakani-router robustness
# answers (our caller, same settings as our labels), jev answers, and every router call in router_usage
DEC="typesafe/jev-1.14=<jev cache> liquid/d1.3-ultra=<d1.3 cache>"
python submit/jev_rows.py answers --predictions <pred> --decisions $DEC
docker compose run --rm cpu submit/fill_answers.py --predictions /routerarena/<pred> --max-usd 10
python submit/jev_rows.py usage --predictions <pred> --decisions $DEC
python submit/router_usage.py --predictions <pred>
```

## Citation

```bibtex
@misc{mariapan2026prakanirouter,
  title        = {Prakani Router},
  author       = {Mariapan, Vijay},
  organization = {artelligence.ai},
  year         = {2026},
  howpublished = {\url{https://github.com/Prakani/prakani-router}}
}
```

## License

Apache-2.0. Base models: vllm-sr/d3-mini (Apache-2.0), embeddinggemma-2 (Apache-2.0).
