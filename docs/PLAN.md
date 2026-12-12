# Plan: Prakani Router 1.0 on RouterArena

> Released 2026-12-02 as Prakani Router 1.0: see [README.md](../README.md) for the final router and result. The notes
> below record how the plan changed along the way.

> Current direction (2026-11-24): the original five-model labelling and d3 routing plan below is paused after the
> stage-1 router failed to beat v4.1-flash on held-out items. Evaluate the fixed jev/Gemma cascade and test
> alternatives for non-multiple-choice queries on external data under a small stated budget. Confirm jev's
> eligibility as an answering model before submission. Fix the candidate using external data before any full
> RouterArena run; estimate its call cost and log the run in advance. See `experiments.md` for results.

## Target

[RouterArena](https://github.com/RouteWorks/RouterArena) ranks routers by the **Acc-Cost Arena** score
(`router_evaluation/compute_scores.py`):

    C = (log2 200 - log2 cost) / (log2 200 - log2 0.0044)      cost = USD per 1,000 queries
    S = 1.1 * acc * C / (0.1 * acc + C)

Around 81% accuracy at $0.66 per 1K, +1 point of accuracy is worth +0.8 points of S and halving
cost +1.1. Cost counts about as much as accuracy. Model size is not scored; it only enters through cost.

Splits of the HF dataset `RouteWorks/RouterArena` (answers included): `sub_10` 809, `full` 8,400, `robustness`
420 (selection flips under prompt noise; no answer calls).

## Decisions (2026-11-21)

| Decision | Choice |
|---|---|
| Router model | vllm-sr/d3-mini (4.5B), LoRA fine-tune, trained on the RTX PRO 6000 96 GB |
| Router cost | declared in `router_usage` on every row; about $0.03 per 1K queries, ~0.1 point of S |
| Release | open source: weights at HF `Prakani-Harness/prakani-router-1.0`, code at `github.com/Prakani/prakani-router` |
| Proposed pool | `deepseek/deepseek-v4-flash`, `google/gemma-4-31b-it`, `qwen/qwen3-235b-a22b-2507`, `google/gemini-3-flash-preview`; to be confirmed against external benchmarks |
| Labelling budget | estimated $19-34 for the 4-model pool on 16,387 items (2026-11-22, before a pilot); not yet approved |
| External items | 16,387 from 39 public sources, 1,048 dropped for overlap; MMLU-Pro test items outside RouterArena used (no train split exists) |

## Rules (RouterArena README, enforced)

Entries are removed when their picks on the public `sub_10` queries reflect those queries' labels. Therefore:

1. No RouterArena query, label, template or config is used to train, fit or tune anything, including `sub_10`
   and other teams' prediction files (their per-model accuracies must not choose our pool).
2. Training items are deduplicated against all RouterArena prompts (exact and 8-word-shingle near duplicates).
3. Training prompts use our own varied formats, so the router cannot learn RouterArena's instruction templates.
4. Every tuning decision is made on our own held-out split. RouterArena runs are few, at the end, and logged.
5. Before submitting, run the public-vs-rest check on our own predictions and publish it.

## Inference parity

RouterArena grades the answers we submit; it does not re-call models, and its README allows the router's own calls.
Our caller (`callers/pool.py`) is therefore both the labelling path and the submission path: same prompt handling,
same arm settings (reasoning on/off is part of the arm name, as RouterArena's `@high` / `@low` / `@default`
aliases), same provider pinning. For the submission the prompt is RouterArena's own query text, sent as one user
message. Open: the output cap (RouterArena's pipeline sets none; ours is 8,192, 32,768 for reasoning arms) and
which arms' settings to declare in the PR config.

## Steps

1. **External item set** (`build/`): public train / dev splits covering RouterArena's broad domains (math, code,
   science, knowledge, reasoning, language, ...), with gold answers and auto-gradable formats; overlap check;
   train / held-out split grouped by passage (same context) or, without one, by normalised question.
2. **Cost estimate**: token counts per pool model on a sample, before approving the budget.
3. **Pool runs** (`callers/`): every pool model on every item, append-only cache, graded -> per-(item, model)
   correctness and real token cost.
4. **Router training** (`train/`): d3-mini LoRA predicting, for each pool model, the expected score of its answer in
   [0, 1]: the d3 yes/no question ("does model X answer this well?") trained with a soft target, P(yes) = the graded
   score. Binary tasks give 0/1; continuous ones (translation) give their score, so no task is thresholded. Noise and
   paraphrase augmentation for robustness, checkpoint averaging.
5. **Selection rule** (`router/`): per query, the model maximising predicted score - lam * expected cost (cost from
   the model's typical tokens at RouterArena prices); lam chosen on held-out data to maximise S. The same objective
   defines the reference frontier (`eval/frontier.py`), so training target, routing rule and evaluation agree.
6. **Score** on RouterArena `sub_10` (pipeline check only), then `full` and `robustness`; self-audit; re-score on
   the latest `main` prices; PR with config, predictions, router class and audit.

Recipe: gold labels from our own runs,
LoRA through d3's own inference, weight soups, contamination audit, thresholds on held-out data,
resumable jobs and append-only caches.

## Plan: Prakani Router 1.2 / 1.3 (2026-12-11, approved by the user: "lets do all")

Goal: a clear #1 on RouterArena at the 2026-12-08 prices (now: 1.1 77.69, #3; DT-Router 78.30, Liner v2 77.92).
Rules above unchanged: every choice on our val split, held-out reported, every run declared in experiments.md.

| phase | what | cap | gate |
|---|---|---|---|
| A | 1.2 = 1.1 + step 1 on detected fixed-label queries (`submit/label_detect.py`) + cost weight 50.1; RouterArena full + robustness at the 12-08 prices, in a separate worktree at upstream 59dc9c7 | $0.50 | checkpoint only: nothing is tuned on its result |
| B1 | mid-tier 12-08 models (gemini-3.1-flash-lite, gpt-5-mini, qwen3-coder-next, deepseek-v4-pro) on the 230 phase-1 items + 95 held-out LiveCodeBench items | $1.50 (B1 + B2) | phase 1's: oracle gain >= 0.5 at lam 50 and val acc >= 0.75 |
| B2 | pplx-decider-v1.3, one multi-question call per item (task, difficulty, reasoning need) as step-2 features or a d3-mini replacement | (in B) | >= +0.3 held-out S, val agreeing |
| C | fine-tuned embeddinggemma-2 single-pass router in place of d3-mini (saves $0.078/1K) | $0 (local GPU) | >= +0.3 held-out S, val agreeing |
| D | label the 594 LiveCodeBench items on the final arms and the train items for any arm that passed B1 (or a fully trained gemma@think), retrain d3-mini, one final RouterArena run as 1.3 | ~$6 | val choice, held-out confirmation, then one RouterArena run |

Lesson carried in: a new arm scored by val-fitted ridges is always over-routed (inkling, gemma@think, ling), so an arm
that passes B1 is judged only after train labels and a retrained router (D).
