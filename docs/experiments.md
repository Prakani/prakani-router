# Experiments log

Every run, decision and RouterArena scoring run, newest last.

## 2026-11-21: project set up

Layout, plan and rules in `docs/PLAN.md`. No data, runs or API spend yet.

## 2026-11-22: external item set (step 1)

`make items` -> `data/items.jsonl`: **16,387 items** from 39 public sources (`build/sources.py`), 13,919 train /
2,468 held-out (15% by prompt hash). Tasks: mcq 6,566, label 3,450, math 3,271, short answer 1,900, translation
800, chess 400. Domains: MMLU-Pro 3,000, math 2,771, medicine 1,800, reading 1,500, MMLU 1,466, ethics 1,200,
trivia 1,000, science 800, translation 800, language 600, reasoning 550, finance 500, chess 400.

**Overlap check** (`build/overlap.py`, exact text or >= 50% of 8-word shingles in RouterArena's Question / Context
/ Options, all three splits): 1,048 items dropped, listed in `data/overlap_dropped.jsonl`. MMLU-Pro 922 (RouterArena
draws from its test split), MMLU 62, AIME 22, FinQA 16, WMT19 validation 17, a few elsewhere.

Decisions and caveats:
- **MMLU-Pro test items not in RouterArena are used.** MMLU-Pro has no train split (validation is 70 items);
  RouterArena uses about 2,700 of its 12,032 test items, and every one that overlaps is dropped. To be stated in the
  submission. WMT19 validation and AIME are used the same way.
- **ChessInstruct's task text is RouterArena's template**: the first build flagged all 14,838 usable rows as exact
  overlaps. Chess items now carry our own instruction; only the game (moves and result) is kept and checked, and
  no game overlaps.
- **Not covered yet** (about 1,380 RouterArena items, 16%): code (LiveCodeBench-style, needs a sandboxed test
  runner), music theory, geography, Chinese archival science. TriviaQA stands in for OpenTDB / QANTA trivia.

## 2026-11-22: labelling cost estimate (no API call)

`make estimate`: 4.07M input tokens (d3-mini tokenizer, +60 per prompt for instructions); output assumed per task
(mcq 200, label 80, short 40, math 400, AIME 900, translation 1.3x input, chess 60) = 3.50M tokens. At
RouterArena's prices: deepseek-v4-flash $1.07, gemma-4-31b $1.99, qwen3-235b $3.23, gemini-3-flash $12.53;
**pool $18.81, $34 if outputs are twice as long**. Output lengths still to be measured by a pilot.

RouterArena's own inference (`llm_inference/model_inference.py`): OpenRouter models are called with one user
message and default settings; Gemini through Google's API with `thinking_budget=0`. gemma-4-31b has no endpoint
there. The labelling runs and the final RouterArena inference must use one caller with the same settings, or the
router learns from answers that differ from the ones it is scored on.

## 2026-11-22: pool pilot (215 items x 4 models)

`callers/pool.py` (OpenRouter, one user message, reasoning off, providers pinned without fallbacks: DeepInfra for
deepseek-v4-flash and qwen3-235b, Novita for gemma-4-31b, Google AI Studio for gemini-3-flash). 215 train items,
5-10 per source (`runs/pilot_ids.txt`). Report: `eval/pool_report.py` -> `runs/pilot_report.txt`.
**Actual spend: $0.38** (smoke $0.007, pilot $0.30, Gemma rate-limit retries $0.001, re-runs $0.08).

Fixed after a look at wrong answers: math grader (`\frac14` vs `\frac{1}{4}`, "759 million" vs 759); the ETHICS
commonsense / virtue prompts asked no question (added in `prompts.py`); max_tokens 4096 -> 8192 (qwen3-235b was cut
off on 19 of 215). Cached rows now carry a prompt hash and re-run when their prompt changes; the report regrades
from the stored responses.

| | deepseek-v4-flash | gemma-4-31b | qwen3-235b | gemini-3-flash |
|---|---|---|---|---|
| accuracy (215) | 0.828 | 0.834 | 0.810 | 0.840 |
| $ / 1K queries (RouterArena prices) | 0.066 | 0.145 | 0.655 | 0.845 |
| math output tokens / item | 770 | 725 | 2,179 | 602 |

Oracle (cheapest correct model per item): **0.886 at $0.080 per 1K**, +5.8 points over deepseek-v4-flash alone at
about the same cost. The headroom comes from models failing on different items, not from one stronger model.

Findings:
- **qwen3-235b is dominated**: lowest accuracy, 10x deepseek's cost; it loops on math and chess (6,323 output tokens
  per chess item, 9 answers still hit 8,192).
- **No strong escalation model**: gemini-3-flash without thinking is only +1.2 points over deepseek-v4-flash.
- **Translation does not separate models** (chrF 0.64-0.67 for all four); chess is weak for all (5 items).
- Small sample (215 items, 5 per source), and the mix is easier than RouterArena's and has no code.

Full-set extrapolation: **$24 actual ($26 at RouterArena prices)** for all four models on 16,387 items.

## 2026-11-23: pilot 2, newer models on the cheapest providers (215 items, $0.30 actual)

Callers now pin the cheapest OpenRouter endpoint per arm (`provider.only`): KT for gemma-4-31b, the AI Studio flex
tier for gemini-3-flash, Relace fp4 for glm-5.3-flash. Baidu fp8 is the cheapest for DeepSeek but is mostly rate-limited
upstream, so DeepSeek arms take an ordered fp8 list (Baidu, DeepInfra flex, StreamLake, DeepInfra) and each row
records the provider that answered: DeepInfra served 90-95%. glm-5.3-flash allows no reasoning-off mode on any
endpoint. Scores are always charged at RouterArena's prices, so the provider only changes what we pay to label.

| Arm | Acc | $/1K at RouterArena prices | Full set, actual |
|---|---|---|---|
| deepseek-v4-flash | 0.836 | 0.068 | $0.73 |
| deepseek-v4.1-flash | 0.837 | 0.306 | $1.79 |
| deepseek-v4.1-flash@high | 0.852 | 1.387 | $8.97 |
| glm-5.3-flash (always reasons) | 0.842 | 0.986 | $2.56 |
| gemma-4-31b-it | 0.806 | 0.164 | $2.17 |
| gemini-3-flash-preview | 0.863 | 0.859 | $6.96 |

Cheap provider vs first provider (same 215 items): v4-flash 0.836 vs 0.828, gemma 0.806 vs 0.834, gemini 0.863 vs
0.840. These gaps are within noise at n=215 (one item = 0.47 points), with no consistent direction.

Oracle (cheapest correct arm per item), best pools by S: v4+v4.1+glm+gemini 0.914 at $0.152 (S 88.4);
v4+v4.1+gemma+gemini 0.904 at $0.106 (88.1); v4+v4.1+gemini 0.904 at $0.143 (87.7). Reasoning-high v4.1 adds
accuracy but costs more than it gains in S (chess alone averages 21k output tokens; glm 29k, 7 truncated at 32k).
These are ceilings on easy items with no code; the differences between pools are smaller than the noise.

## 2026-11-23: fixes from an external review (Codex)

1. The "oracle" (first arm by average cost scoring >= 0.5) was not a ceiling and mishandled translation's continuous
   score. Replaced by `eval/frontier.py`: per item, the arm maximising score - lam * cost, swept over lam, using
   actual per-item scores and costs. Pilot 2 on 6 arms: best S 89.9 (score 0.928, $0.132 per 1K). Best 4-arm pool
   v4-flash + v4.1-flash + glm-5.3-flash + gemini-3-flash, S 89.1; the next ten pools are within 1 point (noise).
2. Training target changed from yes/no to a soft expected score (PLAN step 4), with the routing rule using the same
   score - lam * cost objective.
3. Split leak confirmed: 83 NarrativeQA, 20 MultiRC and 10 FinQA held-out items shared a passage with training, and
   19 passage-free held-out items repeated a training question (AIME, MATH, MMLU-Pro, WSC). The split is now grouped
   by passage, else by normalised question (`build/resplit.py`; ids unchanged, so the caches stay valid):
   13,975 train, 2,412 held-out, 0 shared.
4. Inference parity: documented in PLAN; our caller is also the submission path.
5. Math grader: "number + words" now keeps the number only when the words are not a scale word (thousand, million,
   ...); scale words are dropped only for FinQA, whose gold answers are in the table's unit. Also: escaped `\$`,
   gold answers with alternatives ("080 or 081 (both were accepted)"). Regrading all cached math answers changed 14
   grades, all 0 -> 1 (FinQA "$759 million", GSM8K "\$9.00", "200 days", "1/4"); none went down.

## 2026-11-23: stage 1 (4,199 items, 5 arms) and the routing-signal checks

Sample: `build/sample.py`, whole passage groups, each source in proportion (3,606 train, 593 held-out), including
the pilot items. Spend: v4-flash $0.16, v4.1-flash $0.44, gemma $0.49, gemini $1.75, glm (running).

Embedding baseline (`eval/baseline.py`: embeddinggemma-2 on the query content, ridge per arm for score and cost,
lam chosen out-of-fold), 4 arms, 593 held-out items:

| | Score | $/1K | S |
|---|---|---|---|
| v4-flash only | 0.838 | 0.064 | 82.9 |
| v4.1-flash only (best single) | 0.878 | 0.296 | 84.4 |
| gemma only | 0.866 | 0.173 | 84.2 |
| gemini only | 0.902 | 0.971 | 84.0 |
| baseline, 3,604 train | 0.861 | 0.136 | 84.1 (-0.4 vs best, 95% -2.3 to +1.4) |
| frontier | 0.950 | 0.100 | 92.2 |

Learning curve flat (500: 83.5, 1,000: 83.9, 2,000: 83.9, 3,604: 84.1). Accuracy-only routing 0.888 < gemini
0.902. The baseline predicts difficulty (per-arm correctness AUC about 0.70) but not which arm wins when two
disagree (gemma vs v4-flash, 11.9% of items: AUC 0.49).

Noise check (`eval/noise.py`, 500 held-out items asked again, $0.06): v4-flash flips its grade on 8.6% of binary
items between two runs (8.4% when the same provider answered both), gemma 4.7%; v4-flash and gemma disagree on
11.9%. v4-flash's two runs alone reach a frontier of 0.880 against 0.838 single; across both arms 0.916. So about
half of the cross-model frontier gap is sampling luck at default temperature, which no router can predict.

## 2026-11-23: d3-mini router on stage 1 (4 arms)

`train/train_router.py`: d3-mini LoRA, one noul question per arm ("will <model> answer this query correctly?"),
soft target = graded score; 3,181 train / 423 val (passage-grouped) / 593 held-out; 2 epochs, 796 steps, 45 min on
the PRO 6000. Parity with d3 inference exact (gap 0.00000). Val loss 0.565 -> 0.343 (best at step 600).

Held-out (`eval/router_eval.py`; lam, threshold and best single arm all chosen on val):

| Router | Score | $/1K | S | Per-arm AUC | Disagreement AUC |
|---|---|---|---|---|---|
| v4.1-flash only (best on val) | 0.878 | 0.296 | 84.4 | | |
| embedding baseline, lam rule | 0.850 | 0.111 | 83.3 | 0.702 | 0.515 |
| d3-mini, lam rule | 0.837 | 0.067 | 82.8 | 0.781 | 0.501 |
| d3-mini, escalation (chosen on val: hardest 5% to gemini) | 0.849 | 0.143 | 83.0 | | |

d3-mini predicts difficulty much better than the embedding baseline (AUC 0.78 vs 0.70) but, like it, cannot tell
which arm wins when two disagree (0.50). Its hard bin is real: on the hardest 10% of held-out (by P(v4-flash
correct)) v4-flash scores 0.52 and the others 0.58-0.65; on the easiest 60% all arms score 0.93-0.96.

Escalation grid on held-out (diagnostic only, not a selection): v4-flash with its hardest q% sent to one stronger
arm never exceeds 84.5 S, the same as the best single arm (84.4). At RouterArena prices the accuracy bought on hard
items costs about as much S as it earns, because the pool's arms are close (0.84-0.90), hard on the same items, and
half their disagreements are sampling noise.

Conclusion: with this pool, on our items, no router beats a single model. A pool where the arms differ systematically
on identifiable queries is needed: a reasoning arm for hard math / chess / code (pilot: v4.1-flash@high chess 0.8 vs
0.2-0.6, math 0.93), and code items, RouterArena's largest uncovered category.

## 2026-11-23: reasoning escalation arm on d3's hardest items

deepseek-v4.1-flash@high run on the hardest 20% of val (85) and held-out (119) items, ranked by d3-mini's predicted
score for v4-flash (`runs/hard20_ids.txt`; 16 were cached from the pilot). Actual spend $0.36; at RouterArena prices
$3.2-4.8 per 1K on these items, against $0.07-1.3 for the other arms. `eval/escalate_test.py`, `runs/hard20_escalate.txt`.

On the hard items, @high scores 0.76 (val) / 0.76 (held-out), against 0.68-0.74 / 0.66-0.78 for the four arms: no
clear gain, at 3-40x the cost. Per task (both parts): chess 0.57 vs v4.1 0.39 and gemini 0.68 (10 of 28 cut off at
32K tokens), mcq 0.82 vs 0.70 / 0.78, math 0.74 vs 0.72 / 0.70, short-answer and translation slightly worse.

Escalation chosen on val: 0% for every default arm. The held-out grid (diagnostic only) falls monotonically from 0%:
every escalation share lowers S (v4.1-flash 84.4 at 0% to 82.2 at 20%).

Conclusion: a reasoning arm does not create a routing gain on our non-code items; the hard items are hard for every
model, reasoning included. Next: code items (LiveCodeBench), where reasoning models differ most.

## 2026-11-23: code items

`build/build_code.py`: all six LiveCodeBench releases (1,055 problems). 385 overlap RouterArena (exactly its
LiveCodeBench count) and are dropped; 76 dropped because their kept tests exceed 20 MB; 594 kept (335 stdin, 259
functional; 95 held-out; AtCoder 335, LeetCode 259; easy 190, medium 196, hard 208). Up to 30 tests per problem
(public first), in `data/code_tests/`. Bias: the size drop removes large-input problems.

Grading: `callers/run_code.py` in the `sandbox` service (no network, no API key, project read-only, grades written
to `data/code_grades/`); per test a fresh process with 6 CPU-s, 2 GB, 16 MB file and 64-process limits; all tests
must pass. `grade.py` only looks grades up, so reports never run code. Hand checks: correct stdin and functional
solutions pass all 30 tests; wrong answer, infinite loop, memory blow-up, network call and missing code block all
score 0.

## 2026-11-23: RouterArena sub_10 reference look (declared before running)

A single planned look at RouterArena's own evaluation, to learn where a single model lands on its scale and to test
the submission path end to end: router `prakani-baseline-v41` (every query to deepseek/deepseek-v4.1-flash, chosen on
our own held-out items before this run), sub_10 (809 queries). Answers come from our caller (`submit/fill_answers.py`,
the labelling settings: reasoning off, cheapest DeepSeek endpoints, 8,192-token cap) and are scored by RouterArena's
`llm_evaluation/run.py`. Declared in advance: nothing about the pool, the router or its settings is changed because of
this result; RouterArena data is not used for training, tuning or selection.

Result (`runs/ra_sub10_baseline_eval.log`): 809/809 answered (no cut-offs, no failures), actual spend $0.04.
RouterArena's evaluator: accuracy 0.7545, $0.153 per 1K queries, RouterArena score 74.59 on sub_10 (RouterArena notes
sub_10 is generally easier than full; the leaderboard is on full). Per-dataset results were not examined.

## 2026-11-23: gemini-3-flash-preview retired

gemini-3-flash-preview is retired (still listed on OpenRouter today, but not usable for a submission). It is dropped
from the pool: `callers/pool.py` refuses to call it (`RETIRED`); its stage-1 cache is kept for reference only. Without
it, the best single arm on our held-out items is unchanged (deepseek-v4.1-flash, S 84.4).

## 2026-11-23: jev-1.14 (decision model) on multiple-choice and label items

`callers/jev_answer.py`: typesafe/jev-1.14 through OpenRouter's Decisions API, the item's context and question as the
state, its options (or labels) as the criteria of one "choice" question; the most likely option is the answer. All
2,442 stage-1 mcq/label items (403 held-out), actual spend $0.05; RouterArena price $0.042 per million input tokens,
output free. `runs/jev_stage1_compare.txt`, `runs/jev_cascade.txt`, `eval/jev_cascade.py`.

Same items (all 2,442): jev acc 0.878 at $0.020/1K (S 87.6); v4-flash 0.875 / $0.035 (86.8); v4.1-flash 0.891 /
$0.131 (86.7); gemma 0.892 / $0.115 (87.0); glm 0.909 / $0.421 (86.3). Held-out: jev 0.891 / S 88.8, best other
gemma 0.906 / S 88.1. jev is weaker on MMLU-Pro (0.828 vs v4.1 0.867) and MedMCQA (0.787 vs 0.865), stronger on
PubMedQA (0.979 vs 0.918) and several SuperGLUE / Ethics sets.

jev's top probability is informative: items with confidence >= 0.99 (44%) are 0.988 correct, 0.90-0.99 (24%) 0.929,
0.70-0.90 (16%) 0.824, 0.50-0.70 (9%) 0.600, < 0.50 (6%) 0.449.

Cascade (always call jev; below a confidence threshold chosen on train items, also call a stronger arm and use its
answer; both paid), held-out:
- jev -> gemma-4-31b, threshold 0.69, 14% escalated: acc 0.926, $0.052/1K, S 90.9 (best single arm on these items:
  gemma 0.906, $0.120, S 88.1)
- jev -> v4.1-flash, threshold 0.58, 9% escalated: acc 0.908, $0.051/1K, S 89.4
- jev -> glm-5.3-flash, threshold 0.69, 14% escalated: acc 0.938, $0.210/1K, S 90.0

First routing gain on our items: +2.0 accuracy points at under half the cost of the best single arm, on the item
types that make up 74% of RouterArena's queries. Open questions before relying on it: whether RouterArena accepts a
decision model as the answering model (its jev-1.13 entry is marked router-side only; the jev-1.14 entry is not),
and how the choice is turned into answer text in the format each query asks for.

## 2026-11-23: inkling-2-mini as jev's fallback (negative)

Question: is thinkingmachines/inkling-2-mini (not in RouterArena's price table; OpenRouter list price $0.075 in /
$0.30 out per M, the price a PR would add) a better fallback for jev than gemma-4-31b?

Run: the 768 stage-1 multiple-choice/label items where jev's top probability is < 0.90 (651 train, 117 held-out),
reasoning off, PrimeIntellect fp4 (flex first). 768 ok, 0 failed, 3 cut at max tokens, 2 without a readable answer;
$0.029 spent. `eval/jev_cascade.py` now compares every fallback with thresholds <= 0.90 (chosen on train), on the
same 403 held-out items. Output: `runs/jev_cascade_inkling.txt`.

| fallback | threshold (train) | held-out acc | $/1K | S | escalated |
|---|---|---|---|---|---|
| gemma-4-31b | 0.70 | 0.926 | 0.052 | **90.9** | 14% |
| glm-5.3-flash | 0.70 | 0.938 | 0.210 | 90.0 | 14% |
| deepseek-v4.1-flash | 0.59 | 0.908 | 0.051 | 89.4 | 9% |
| inkling-2-mini | 0.51 | 0.886 | 0.034 | 87.8 | 6% |
| (jev alone) | | 0.891 | 0.020 | 88.8 | 0% |

On all 768 unsure items inkling scores 0.59 vs gemma 0.75 (jev itself 0.72 on held-out unsure items); weaker on
every source (MMLU-Pro 0.61 vs 0.78, MedMCQA 0.55 vs 0.67, CB 0.41 vs 0.81). Escalating to it makes the router worse
than jev alone. Decision: gemma stays the fallback; inkling-2-mini is not added to the pool.

## 2026-11-23: Prakani Router (jev + gemma fallback) on RouterArena sub_10 (declared before running)

Router (RouterArena `router_inference/router/prakani_router.py`, config `prakani-router`): queries with lettered
options (generic parser: a run of option lines A, B, C... in order, at least two; never the instruction text) go to
jev-1.14 via the Decisions API; top probability >= 0.70 -> jev answers "\boxed{<letter>}", otherwise
gemma-4-31b answers (jev's call in router_usage). All other queries -> deepseek-v4.1-flash. Threshold 0.70 and the
fallback were chosen on our train items (`runs/jev_cascade_inkling.txt`).

Parser checked on our own items only: 6,566/6,566 multiple-choice found with the right option count, 0 of 10,415
other items (math, code, chess, open, translation, label) flagged. On RouterArena it flags 571/809 sub_10 and
5,921/8,400 full queries: recorded as a diagnostic only. Rule, fixed now: the parser, threshold and models are
not changed in response to RouterArena queries or scores; only a crash or a pipeline bug may be fixed, and any such fix
is logged here. This run is a single check of the finished router against the baseline (always v4.1-flash, sub_10
74.59), not a tuning step.

Budget: jev on 571 queries (~$0.02) and gemma for fallback and optimality rows (cap $1.00); v4.1-flash answers are
reused from the baseline cache.

Result (run once, nothing changed after it). Spend: jev $0.015, gemma $0.060 (809 queries: fallback and optimality
rows); v4.1-flash reused. RouterArena checks passed; 0 abnormal entries.

| | acc | $/1K | RouterArena score |
|---|---|---|---|
| baseline: always v4.1-flash | 0.7545 | 0.153 | 74.59 |
| **Prakani Router** | **0.7595** | **0.105** | **75.41** |

By branch, against the baseline on the same queries:

| branch | n | router acc | $/1K | v4.1 acc | v4.1 $/1K |
|---|---|---|---|---|---|
| jev confident (>= 0.70) | 452 | 0.907 | 0.025 | 0.885 | 0.100 |
| jev unsure -> gemma | 119 | 0.580 | 0.158 | 0.630 | 0.173 |
| no lettered options -> v4.1 | 238 | 0.569 | 0.243 | 0.569 | 0.243 |

jev is both more accurate and 4x cheaper on the queries it is sure of. On the unsure ones gemma is 5 points below
v4.1 here (n=119, about +-4.5 points standard error), while on our held-out data gemma was the better fallback (0.803
vs 0.778 on jev-unsure items). Per the rule above, the fallback is not changed on this result.
Logs: runs/ra_sub10_router_{fill,infer,eval}.log.

## 2026-11-24: bounded code comparison (declared before calls)

Compare v4.1-flash, gemma-4-31b and glm-5.3-flash on 72 external LiveCodeBench items sampled with seed 20261124,
stratified by train/held-out, stdin/functional and difficulty (48 train, 24 held-out). IDs: `runs/code_compare_ids.txt`.
Use the existing caller and sandboxed grader. One invocation, two workers, $2 actual soft stop; stop if a successful
response omits its charge. This is a small screening test, not a basis for leaderboard tuning. Hold-out items are
reserved for checking a choice made using the train items. No RouterArena query is used in model selection.

Eligibility check (local RouterArena checkout): README allows own model calls and requires earlier cascade calls in
`router_usage`; jev-1.14 is priced in `model_profiles.yaml`, unlike jev-1.13 it has no router-only note. This is not
an explicit statement that Decisions API outputs are accepted as final answers; maintainers' interpretation remains
unconfirmed. `submit/jev_rows.py` records jev in answer usage when jev answers and in router usage on fallback rows.

External multiple-choice diagnostic (`eval/complex_mcq_check.py`, existing stage-1 caches, no new calls): held-out
MedMCQA n=39, fixed jev/Gemma cascade 0.795 vs v4.1 0.923; train n=205, 0.849 vs 0.854. Held-out MMLU-Pro n=128,
0.945 vs 0.867; train n=604, 0.877 vs 0.868. These source samples are small and exploratory; they do not justify
source-specific routing or tuning on RouterArena. Accuracy alone also omits the cascade's cost advantage.

Code comparison result: v4.1 and Gemma completed all 72 items for $0.0233 and $0.0341 actual respectively. On 48
train items v4.1 passed 35/48 at $1.492 per 1K (RouterArena prices), Gemma 38/48 at $0.558; on 24 held-out items
both passed 21/24, at $0.989 and $0.598 respectively. Each model had one truncated answer across the 72. These
estimates use a difficulty-balanced sample and at most 30 tests per problem; they are not benchmark projections.
GLM was stopped after its endpoint stalled with only 16 responses completed; the paid run reported $0.0574 before
GLM and the cached GLM charges total below $0.01 (any in-flight charges when stopped are unknown). No GLM comparison
is claimed. Sandbox grades and paired report: `data/code_grades/code_grades.jsonl`, `eval/code_compare.py`.
Decision: evidence is insufficient to change the fixed benchmark candidate or choose a complex-task model; no full
RouterArena run was started. A larger external comparison with a fresh holdout is needed before changing the branch.

## 2026-11-24: Prakani Router, full RouterArena run and robustness (approved, cap $3)

Same router, unchanged since the sub_10 check. Spend: jev $0.147 (5,628 new decisions incl. robustness), gemma
$0.099 (1,144 queries), v4.1-flash $0.239 (2,241 queries); total about $0.48. 0 failed calls, 0 abnormal entries, all
RouterArena checks passed for full and robustness.

| | acc | $/1K | RouterArena score | robustness |
|---|---|---|---|---|
| Prakani Router (full, 8,400) | 0.7430 | 0.113 | **73.86** | 0.886 |

Our cost is low; accuracy is the gap.

| branch | n | acc | $/1K | share of cost |
|---|---|---|---|---|
| jev (confident) | 4,658 | 0.897 | 0.026 | 12% |
| gemma (jev unsure) | 1,263 | 0.578 | 0.162 | 21% |
| v4.1-flash (no lettered options) | 2,479 | 0.538 | 0.265 | 67% |

The open-answer branch is the weak part (most wrong answers: long-text QA and quiz-bowl style trivia). The per-dataset
breakdown was looked at as a diagnostic only; any change must be chosen on our own data, not on these numbers.
Files: runs/ra_full_prakani-router_predictions.json, runs/ra_full_router_{fill,infer,eval}.log.

Cost note: OpenRouter's `deepseek/deepseek-v4.1-flash:batch` ($0.05 in / $0.15 out per M, asynchronous) is about 25%
cheaper on output than our baidu endpoint; use it for future large labelling runs (not for RouterArena answers, to
keep one endpoint per arm).

## 2026-11-24: answer checker (verifier) on our own data (declared before results; no API spend)

Idea (a d3 model reading generated text): d3-mini reads the query plus a model's answer and
predicts "is the proposed answer correct?" (noul, soft target = graded score). If it finds v4.1-flash's wrong answers
much better than the question-only router (whose top-20% escalation to a reasoning arm gave no gain), a cascade
v4.1-flash -> checker (local, $0 in the score) -> stronger model becomes worth building.

Data `data/verifier_v1.jsonl` (`build/verifier_data.py`): 5 arms' graded answers on the 4,199 stage-1 items (v4-flash,
v4.1-flash, gemma, glm-5.3-flash, gemini-3-flash); query start and answer end kept (3,000 chars each). Train 15,913,
val 846 (v4.1 + glm answers on val groups), held-out 2,965. Run `runs/verifier-v1` (`train_router.py --instruction
"Is the proposed answer to this query correct?"`, batch 8 / grad-accum 4, 2 epochs, eval every 400), A5000 (GPU 1).
Smoke: parity 0.00000; untrained val loss 0.243.

Test (`eval/verifier_test.py`, held-out only): rank v4.1-flash's held-out answers by the checker; the lowest 10/20/30%
take glm-5.3-flash's or gemma's existing answer. Compared with random, the question-only router
(`runs/router-s1-4arms`) and an oracle; AUC for finding wrong answers; paired bootstrap intervals. Decision rule:
build the cascade only if checker-minus-question-only is clearly positive (interval above 0) on open answers.

Verifier v1, run note (2026-11-24): the first run (2 epochs, 3,979 steps) was lost to a server shutdown at step 3,375. The best state is kept only in memory and written at the end, so nothing was saved. Its val loss (val split of training items only, never held-out) was best at step 400 (0.351 vs 0.393 untrained) and then rose steadily to 0.65 by step 2,800, which is overfitting. Re-run with `--max-steps 800 --eval-every 100`, all else unchanged. The held-out test and its decision rule are unchanged.

## gemini-3.8-flash as an arm (declared before running, 2026-11-24)
Why: we only have gemini-3-flash-preview (retired); gemini-3.8-flash is the current Gemini Flash in RouterArena's price table.
Run: callers/pool.py, google-ai-studio/flex endpoint (half list price), reasoning off (RouterArena calls Google models with thinking_budget=0). Items: our held-out items (593) plus the jev-unsure items (768), 1,244 unique ids (runs/g38_ids.txt). Estimated $0.78 actual from gemini-3-flash-preview's token counts, cap $1.50, 20-item smoke test first.
Questions: (1) accuracy and RouterArena-priced cost ($0.75/$3.75) per task, against v4.1, glm and gemma on the same items; (2) as the fallback for jev-unsure items, against gemma (0.75 on unsure); (3) as the open-answer arm in place of v4.1, on held-out items. The cascade score is computed with eval/jev_cascade.py on held-out items; the threshold is re-chosen on train items only.
Run note: every gemini-3.8-flash endpoint rejects reasoning off ("Reasoning is mandatory"), so the arm uses `reasoning.effort: minimal`. Smoke test (20 items): 0.85 accuracy, 543 output tokens on average (455 of them reasoning), $0.021 actual ($2.11/1K at RouterArena's list price). The new estimate for the 1,244 items is about $1.31 actual, with the cap at $1.48.
Result (2026-11-24, $0.965 actual, 1,244/1,244 ok). Held-out (593 items), accuracy / RouterArena $ per 1K:
| task | n | gemini-3.8-flash | v4.1-flash | glm-5.3-flash | gemma-4-31b |
|---|---|---|---|---|---|
| math | 119 | 0.941 / 3.99 | 0.882 / 0.84 | 0.874 / 1.78 | 0.857 / 0.35 |
| short | 42 | 0.857 / 0.31 | 0.905 / 0.02 | 0.833 / 0.08 | 0.786 / 0.10 |
| chess | 17 | 0.765 / 6.48 | 0.294 / 0.93 | 0.353 / 12.84 | 0.294 / 0.43 |
| translate | 12 | 0.666 / 0.16 | 0.662 / 0.04 | 0.661 / 0.26 | 0.640 / 0.02 |
| mcq | 277 | 0.953 / 1.07 | 0.903 / 0.16 | 0.935 / 0.49 | 0.895 / 0.14 |
| label | 126 | 0.921 / 0.68 | 0.913 / 0.11 | 0.881 / 0.20 | 0.929 / 0.07 |
| all | 593 | 0.926 / 1.66 | 0.878 / 0.30 | 0.882 / 1.01 | 0.865 / 0.17 |
jev-unsure items (768, all splits): gemini-3.8-flash 0.835 ($1.48/1K), glm 0.792, gemma 0.753, v4.1 0.743. Held-out cascade (jev >= 0.70): gemma fallback + v4.1 open 0.892 / $0.234 (S 85.94); gemini fallback + v4.1 open 0.904 / $0.422 (S 85.90); all non-jev to gemini 0.926 / $1.236 (S 85.21). Our items are easier than RouterArena (v4.1 0.878 here vs 0.538 on RouterArena's open branch), so the S values don't transfer. Gemini's gain is concentrated in math and chess; on short answers v4.1 is better and on translation they tie. Next: gemini on the train items, so the router can learn where it gains.

Verifier v1 result (2026-11-24). Best val loss 0.339 at step 100 (800 steps), held-out 593 v4.1 answers. AUC for finding wrong v4.1 answers: checker 0.850 vs question-only 0.782 (open answers 0.875 vs 0.842; multiple choice and labels 0.826 vs 0.741). Escalating to glm or gemma, checker minus question-only on open answers: every interval includes 0 (best +0.015 [-0.003, +0.036], glm at 20%). The declared rule is not met, so no checker cascade is built. Exploratory (decided after the result): escalating to gemini-3.8-flash instead, the checker beats random on open answers (interval above 0 at all shares) but not question-only (−0.006 to −0.001, intervals around 0). Question-only routing to gemini on open answers gives 0.858 at 10% escalation vs v4.1 0.821. Conclusion: the better ranking does not buy more accuracy than the question-only router, because the strong arms are also wrong on many of the answers the checker flags. Next is gemini as an arm in the question-only router.

## gemini-3.8-flash on train items, router with a gemini arm (declared before running, 2026-11-24)
Run gemini-3.8-flash (flex, minimal reasoning) on the rest of stage1 (about 2,960 items), estimated $2.50, cap $3.00. Then retrain the question-only d3 router (train_router.py, same settings as router-s1-4arms) with arms v4.1-flash, glm-5.3-flash, gemma-4-31b, gemini-3.8-flash. Evaluate on held-out with eval/router_eval.py's cost-accuracy curve, plus the jev-first cascade (jev >= threshold on lettered options, chosen on train items). Success: the held-out curve with gemini dominates the 4-arm router at the same cost.
Result (2026-11-24). Gemini spend on train items $2.14 (+$0.002 retries); every arm covers all 4,199 stage1 items. The first training run ran out of memory on the A5000 (5 arms x 4 items per micro-batch); re-run with --grad-accum 4, best val loss 0.336 at step 400. Held-out (593):
| router | acc | $/1K | S |
|---|---|---|---|
| only v4.1-flash (best single arm on val) | 0.878 | 0.296 | 84.4 |
| only gemini-3.8-flash | 0.926 | 1.656 | 84.4 |
| embedding baseline | 0.899 | 0.657 | 84.6 |
| d3 router-s1-g38 | 0.853 | 0.203 | 82.8 |
| d3 escalate 50% to gemini | 0.907 | 1.118 | 84.0 |
| frontier (perfect knowledge) | 0.952 | 0.106 | 92.2 |
d3 per-arm AUC 0.766, disagreement AUC 0.527 (barely above chance at telling which arm wins). Success rule not met: no router beats the best single arm beyond noise. On our items the routers learn difficulty, not which model wins.

## Hard item set and model screening (declared before running, 2026-11-24)
Why: on our first item set the arms are too close to tell apart (v4.1 0.878 held-out), and no router beat the best single arm. Target from the user: top 3 on RouterArena. RouterArena data stays out of every choice.
Hard set (build/build_hard.py, data/items_hard.jsonl): Omni-MATH difficulty >= 6 with numeric answers (120), HMMT Feb 2025 numeric (14), AIME 2025 (25), TheoremQA numeric (60), SuperGPQA hard (120), BIG-Bench Extra Hard, 5 per sub-task (115), Lichess puzzles rated >= 1800 (80). 534 items after the RouterArena overlap check (23 dropped), held-out share 0.30 (139 held-out). The sources were picked for being hard benchmarks in general. Note: chess and long-context reading were among RouterArena's weakest groups in our earlier diagnostic; chess puzzles were already on the plan before that diagnostic, and no source was sized or tuned from it.
Screening arms: claude-haiku-5.5, gpt-6-luna, gpt-5-nano, gpt-5.6-luna, gpt-oss-120b, qwen3.5-flash-02-23, gemini-3.5-flash-lite, gemini-4-hydrogen (not in RouterArena's price table, $1.5/$7.5), plus the current five. grok-4.1-fast was dropped: OpenRouter lists no endpoint for it. Each runs on its cheapest endpoint with reasoning off, or at the lowest effort where it can't be turned off. Smoke test: 21 hard items (3 per source), then the full hard set for the arms that are worth it, plus held-out items from the first set for finalists. Cap $8 total. Selection: cost-accuracy on the train part of the hard and first sets; confirmation on held-out.
Smoke result (21 hard items, 3 per source; tiny n, used only to pick which arms get the full hard set). Accuracy / RouterArena $ per 1K: gemini-4-hydrogen 0.857 / 17.5, gemini-3.8-flash 0.762 / 8.5, claude-haiku-5.5 0.619 / 0.49, gpt-5.6-luna@low 0.619 / 1.42, v4.1-flash 0.571 / 1.73, gpt-6-luna@low 0.524 / 0.43, glm 0.524 / 7.6, gemini-3.5-flash-lite (minimal) 0.524 / 3.9, qwen3.5-flash 0.476 / 1.3, gemma 0.476 / 0.62, v4-flash 0.381 / 0.20, gpt-oss-120b (low) 0.333 / 0.47, gpt-5-nano (minimal) 0.238, gpt-6-luna and gpt-5.6-luna with reasoning off 0.238. gpt-5-nano, gpt-oss-120b and gemini-3.5-flash-lite reject reasoning off. Spend so far $0.47. Full hard set for: haiku-5.5, gpt-6-luna@low, gpt-5.6-luna@low, v4.1, gemma, v4-flash, gemini-3.8 (cap $4.60). Dropped: hydrogen (cost), glm, flash-lite, qwen3.5-flash, gpt-oss, gpt-5-nano, the reasoning-off luna arms.
Hard-set result (534 items; actual spend this run $3.27, total so far about $3.74). Accuracy / RouterArena $ per 1K, train part (390) | held-out (137):
haiku-5.5 0.505 / 0.47 | 0.416; gpt-6-luna@low 0.497 / 0.46 | 0.445; gpt-5.6-luna@low 0.533 / 1.67 | 0.467; v4.1 0.551 / 1.70 | 0.460; v4-flash 0.397 / 0.21 | 0.365; gemma 0.546 / 0.61 | 0.453; gemini-3.8-flash 0.774 / 7.15 | 0.686. Gemini's gain is concentrated: Lichess puzzles 0.89 vs <= 0.26, BBEH 0.78 vs <= 0.58, AIME 0.95 vs <= 0.81. Chosen on train: arms v4-flash, gemma, v4.1, gemini-3.8 (all already labelled on both sets). haiku and both luna arms are not better than gemma at their cost.
Next: d3 router on the first set plus the hard set (4 arms), jev-first cascade, evaluated on both held-out parts.

Router on first set + hard set (2026-11-24): data/router_s1h_4arms.jsonl (4,733 rows: train 3,544, val 457, held-out 732 = 593 first + 139 hard); arms v4-flash, gemma, v4.1, gemini-3.8. d3 router-s1h-4arms: per-arm AUC 0.803, disagreement AUC 0.637 (embedding baseline 0.734 / 0.614). jev on the 120 SuperGPQA-hard items: 0.383 ($0.0035).
eval/full_cascade.py (jev first on lettered mcq, router for the rest; t and lam chosen on val). Held-out acc / $ per 1K / S, all | first | hard:
- submitted rule (jev >= 0.7 else gemma, open v4.1): 0.806 / 0.510 / 77.4 | 85.5 | 45.3
- jev >= 0.7, everything else gemini: 0.878 / 2.744 / 79.2 | 84.8 | 60.9
- embedding ridge + jev (t 0.85): 0.839 / 0.740 / 79.5 | 85.6 | 55.7 (val S 84.19)
- d3 + jev (t 0.85): 0.857 / 1.562 / 79.2 | 85.7 | 58.0 (val S 82.89)
- mean of d3 and embedding + jev (t 0.85): 0.836 / 0.635 / 79.6 | 85.7 | 55.4 (val S 84.04); arms v4-flash 14%, gemma 36%, v4.1 32%, gemini 18%
Every routed policy is about +2 S over the submitted rule on the mixed held-out; between them they are within noise.

## Bigger router backbones (declared before running, 2026-12-01)
Same data (data/router_s1h_4arms.jsonl), same settings as router-s1h-4arms (grad-accum 4, 2 epochs, LoRA r16), backbone d3-flash, then d3-turbo, on GPU 0 (RTX PRO 6000). Compared by eval/full_cascade.py: t and lam chosen on val, held-out reported. Success: held-out S of the d3 (and mean-of-routers) cascade above d3-mini's (79.2 / 79.6), and disagreement AUC above 0.637.

## More hard training items (declared before running, 2026-12-01)
build/build_hard.py --extra writes data/items_hard2.jsonl: 854 train-only items from the same sources (Omni-MATH numeric from difficulty 5: 220, TheoremQA 130, SuperGPQA hard 180, BBEH 8 per sub-task: 184, Lichess >= 1800: 140). Items whose group hashes to held-out are skipped, so the held-out set is unchanged. Labelled by v4-flash, gemma, v4.1, gemini-3.8 and jev (mcq), with a cap of $6 (user-approved). Then retrain the routers (d3-mini, and the better of d3-flash / d3-turbo) and compare by eval/full_cascade.py as before.
Labelling result: actual spend $3.95 (4 arms) + $0.005 (jev, 180 mcq, accuracy 0.411); all 854 answered. Accuracy / RouterArena $ per 1K: v4-flash 0.447 / 0.20; gemma 0.566 / 0.54; v4.1 0.547 / 1.49; gemini-3.8 0.752 / 6.25. New router data data/router_s1h2_4arms.jsonl: 5,587 rows (train 4,296, val 559, held-out 732, the same held-out rows as before). Training: d3-mini on GPU 1, d3-turbo on GPU 0 (after d3-flash on the old data finishes).

## Result: d3-flash on s1h, d3-mini on s1h2, d3-turbo dropped (2026-12-02)

Same 732 held-out items; columns S for all | first set | hard set (full cascade, jev first on mcq, t and lam chosen on val).

- s1h (val 457): d3-mini 79.2 | 85.7 | 58.0 (val 82.89); d3-flash 79.1 | 85.4 | 55.9 (val 84.05); mean of embedding, d3-mini,
  d3-flash 80.2 | 86.4 | 56.7 (val 84.30). The bigger backbone alone does not help.
- s1h2 (adds 854 train-only hard items; val 559, so val S is not comparable with s1h): embedding 79.9 (val 80.64),
  d3-mini 80.1 | 86.2 | 56.4 (val 80.68), mean of the two 80.6 | 86.7 | 56.1 at $0.67/1K (val 81.30, t 0.85, lam 71).
  The extra hard data helps d3-mini by +0.9 held-out.
- d3-turbo failed before training: its prefix_bidir attention needs state block counts that our training forward does
  not implement. Not ported (d3-flash shows no gain from size); d3-flash on s1h2 trains on GPU0 instead.
- d3-flash on s1h2 (best val loss 0.3933 at step 600): alone 79.5 | 85.4 | 59.1 (val 80.14). Mean of embedding, d3-mini,
  d3-flash: 80.7 | 86.8 | 57.4 at $0.83/1K (val 81.52, t 0.85, lam 50; arms v4-flash 8%, gemma 39%, v4.1 19%,
  gemini-3.8 35%).
- **Chosen on val: the three-router mean (val 81.52 vs 81.30 for embedding + d3-mini), t 0.85, lam 50.**
- Packaging check (eval/prompt_shift.py, router/predict.py: LoRA merged into d3, d3's own inference path). Parity with
  the training preds: max |diff| 0.011 (mini), 0.018 (flash), 0.004 (embeddings); the mean reproduces 80.7 held-out.
  With our own answer-format prompts (callers/prompts.render) instead of content-only text: mean 80.3 | 86.0 | 58.8
  at $1.01/1K (arm changes on 25% of items, mostly between near-equal arms). Robust enough; no retraining.

## 2026-12-02: Prakani Router 1.0, RouterArena runs (declared before running; approved, cap ~$6)

Router fixed before any RouterArena run: jev first on lettered options (t 0.85), otherwise the mean of embedding
ridge, d3-mini LoRA and d3-flash LoRA (runs/router-s1h2-{mini,flash}), lam 50, arms v4-flash, gemma-4-31b,
v4.1-flash, gemini-3.8-flash (submit/route_arena.py; ridge weights runs/release-1.0/ridges.npz). Answers from our
caller (submit/fill_answers.py, labelling settings; gemini-3.8 with reasoning effort minimal, its reasoning tokens
counted in output tokens). Order: sub_10 as an end-to-end smoke test, then full and robustness. Declared: nothing
about the router is changed because of these results.

Router outputs before any answer (no labels): on full, jev answers 3,986 queries (cached decisions, t 0.85);
the rest go to gemini-3.8 3,645, gemma 550, v4.1 197, v4-flash 22. On our held-out items gemini got 35%: the router
predicts RouterArena queries to be much cheaper to answer than our items (gemini $0.87/1K predicted vs $3.01 actual
on our held-out), so the cost term weighs less. lam is not changed for this (it would be tuning on RouterArena
queries).

sub_10 smoke (809 queries, end to end; RouterArena's evaluator): accuracy 0.8457, $0.590/1K, **RouterArena score
80.49** (previous router on sub_10: 75.41; v4.1 alone 74.59). 0 failed, 0 abnormal. Spend $0.42 (gemini-3.8 and
v4-flash answers for every sub_10 query, the optimality rows included). sub_10 is easier than full. Not used to change
anything. Logs: runs/ra_sub10_v1_{fill,infer,eval}.log.

Full and robustness (RouterArena's evaluator, unchanged router):

| | acc | $/1K | RouterArena score | robustness |
|---|---|---|---|---|
| Prakani Router 1.0 (full, 8,400) | 0.8140 | 0.606 | **77.83** | 0.764 |
| previous Prakani Router (2026-11-24) | 0.7430 | 0.113 | 73.86 | 0.886 |

0 failed, 0 abnormal (238 skipped rows are jev optimality rows for queries without lettered options, as on sub_10).
Spend: full $2.25 (gemini-3.8 3,309, gemma 466, v4.1 103, v4-flash 16 new answers), robustness $0 (all cached);
with sub_10, $2.67 in total. Robustness is lower than the rule-based router's: the learned router changes its pick on
more perturbed queries. Our held-out
simulation said 80.7, and the previous router's simulation (77.4) overstated its RouterArena score by 3.5.
Files: runs/ra_{sub10,full,rob}_v1_*.

## 2026-12-02: cheaper gemini-3.8 answers (declared before calls; approved ~$4-5 with the RouterArena re-run)

gemini-3.8 is 95% of the full run's answer cost. A reasoning cap is not available (OpenRouter maps
reasoning.max_tokens 64 to "minimal"; 0 is rejected; 3 probe calls, < $0.01). Test one variant,
`google/gemini-3.8-flash@concise`: same endpoint and effort, plus a system prompt asking for the final answer only in
the format the question asks for. Run on our val items (559) first; keep it only if val accuracy stays within noise
of the current setting and cost drops; then confirm on held-out (732), re-pick lam on val with the new costs (train
gemini costs scaled by the val cost ratio), and re-answer RouterArena's gemini rows once. Cap $1 for val.

Result (val, 559 items; eval/concise_compare.py, eval/swap_arm.py; spend $0.42): @concise cuts gemini's output tokens
595 -> 342 and its cost by 38%, but accuracy falls 0.868 -> 0.848 (paired diff -0.020 +- 0.021; first set -0.014,
hard set -0.037). In the full router (same predictions, gemini's predicted cost scaled by 0.62, t and lam re-chosen on
val) val S is 81.15 against 81.52 now. **Rejected**: not run on held-out, not used on RouterArena.

## 2026-12-02: router cost counted; router re-chosen on val (no API spend)

External review pointed out that the router's own model calls (embeddinggemma-2, d3-mini, d3-flash) were not in
router_usage; RouterArena's README requires them, priced by model_cost/local_pricing.yaml (16-bit weights, listed
parameter counts: embeddinggemma-2 0.74B $0.061/M in, d3-mini 4.54B $0.109/M, d3-flash 8.39B $0.134/M). Token counts:
submit/router_tokens.py (every arm's d3 sequence; no generated tokens, 1 output token per sequence counted anyway).
Re-selection with router cost counted on val (eval/router_cost_select.py; router calls only when jev does not answer):

| router | val S | held-out S | router $/1K, averaged over all held-out items |
|---|---|---|---|
| emb + d3-mini, 4 arms | **80.92** | 80.0 | 0.148 |
| emb + d3-mini + d3-flash, 4 arms (earlier 77.83 run) | 80.73 | 80.1 | 0.314 |
| emb alone, no v4-flash | 80.84 | 80.4 | 0.012 |
| others | 80.43-80.90 | 79.9-80.5 | |

The differences are within noise; by the rule the val best is taken: emb + d3-mini, all 4 arms, t 0.85, lam 45.
Second-seed runs are dropped (each extra d3 pass adds router cost); router-s1h2-flash-s2 was stopped.

RouterArena full with the re-chosen router (emb + d3-mini, lam 45) and every router call in router_usage
(jev on escalated rows, embeddinggemma-2 and d3-mini on all 4,414 routed rows; local prices via
scripts/pricing/local_price.py --write): accuracy 0.8128, $0.7366/1K (answers $5.30, router calls $0.89),
**RouterArena score 77.37**, robustness 0.762. Spend $0.16 (257 new answers). The earlier 77.83 run left its router
calls out; with them counted it would be about 77.28 (+$0.21/1K: embedding 0.009, d3-mini 0.091, d3-flash 0.111).
One evaluator worker hit a transient "dictionary changed size during iteration"; a re-run of the evaluator
completed it (11,398 evaluated, 0 abnormal). Files: runs/ra_full_v2_*, runs/ra_rob_v2_*.

## 2026-12-02: new OpenRouter models, smoke screen (declared before calls; approved ~$0.5)

Models listed on OpenRouter after our pool screen, priced below or near gemini-3.8 (list prices $/M in/out):
tencent/hy4-flash 0.07/0.281, upstage/solar-pro-4-contributor 0.09/0.36, upstage/solar-mini-4-5 0.01/0.04,
inclusionai/lingsante-3.1-air-vl 0.06/0.18, inclusionai/ling-3.2-air 0.5/1.0, xiaomi/mimo-v2.6-flash-mopd 0.5/1.0,
stepfun/step-5 1.0/2.7, amazon/ergo-1.0 1.0/3.0. Items: the 21-item hard smoke set and the 20-item first-set
smoke set (runs/new_models_smoke_ids.txt), reasoning off where allowed. The goal is a model near gemini-3.8's
accuracy at a fraction of its cost; models that look promising get a full train/val labelling (asked separately).
Cap $0.6.

## 2026-12-02: one train/held-out group leak (found by external review)

build_items.py (held-out share 0.15) and build_hard.py (0.30) split by the same group key, so a group hashing between
the two shares could land on both sides. In data/router_s1h2_4arms.jsonl exactly one row is affected:
mmlu_pro:237d12f9b2b7e194 (train) has the same normalised question as theoremqa:237d12f9b2b7e194 (held-out).
build/router_data.py now drops any non-held-out item whose group has a held-out item. The current routers were
trained with that one row; with 1 of 4,296 train rows and 1 of 732 held-out items involved, the held-out numbers are
not materially affected. The next data build uses the fixed script.

RouterArena self-audit (eval/arena_audit.py, runs/ra_full_v2_audit.txt; reported only): sub_10 acc 0.8435, $0.713/1K,
S 79.95; rest acc 0.8095, $0.739/1K, S 77.10; gap +3.4 points (z +2.36), within-dataset gap +2.8 points over 78
datasets. Arm shares are nearly the same on both sides (jev 48.8% vs 47.3%, gemini 44.0% vs 46.0%), and jev and gemini
are each more accurate on sub_10 (0.944 vs 0.924, 0.748 vs 0.709): sub_10's queries are easier for the same models
(RouterArena itself notes sub_10 is easier), not routed differently. No sub_10 or RouterArena data was used in
training or selection.

Smoke result (41 items: 21 hard, 20 first set; tiny n, for triage only; spend $0.23). Accuracy, and extrapolated
cost for our whole item set at RouterArena prices: gemini-3.8 0.805 / $69.1; lingsante-3.1-air-vl 0.732 / $6.0
(7 answers cut at max_tokens); v4.1 0.707 / $12.4; hy4-flash 0.683 / $4.3; mimo-v2.6-flash-mopd 0.634 / $20.3;
gemma 0.610 / $5.0; solar-pro-4 0.585 / $4.6; v4-flash 0.561 / $1.7; solar-mini-4-5 0.537 / $0.7; ling-3.2-air
0.317 / $44.8. step-5 and ergo-1.0 reject reasoning off (not retried: with reasoning on, their output prices
$2.7-3.0/M are close to gemini's $3.75/M). No new model comes near gemini on the hard items (chess 0/3 for all;
gemini 2/3). hy4-flash and lingsante look like gemma-class or better at gemma-class cost.

## 2026-12-03: decision-model screen for step 1 (approved ~$0.50; spent ~$0.25)

Question: does another decision model on OpenRouter's Decisions API answer lettered multiple choice better than
jev-1.14 (step 1)? Candidates from OpenRouter's catalog of decision models (output modality "decisions"), not from
other submissions: perplexity/pplx-decider-v1.3 and pplx-decider-flash-v1.3 (free tier; scored at the published
$0.02 and $0.01 per M), openai/gpt-6-luna-decisions, google/gemini-decision-1, liquid/d1.3-ultra,
microsoft/microsoft-decision-1.1, baseten/bison-1. Same 2,742 multiple-choice / label items as jev
(runs/decision_ids.txt), same state and criteria (callers/jev_answer.py, now with --model and --price-in).
Comparison: eval/decision_select.py, output runs/decision_select.txt.

Decision step alone (2,724 items every model answered): accuracy, and share taken / accuracy at confidence >= 0.85:
jev-1.14 0.828, 67.4% / 0.955; d1.3-ultra 0.844, 69.6% / 0.972; bison-1 0.830, 68.6% / 0.972; pplx-decider-v1.3
0.795, 64.6% / 0.956; gemini-decision-1 0.794, 57.6% / 0.967; microsoft-decision-1.1 0.796, 50.2% / 0.983;
pplx-decider-flash-v1.3 0.740; gpt-6-luna-decisions 0.714 (23 calls failed with no choice). gemini-decision-1
refused 3 prompts (Google input filter).

Whole router (emb + d3-mini, router cost counted), cost weight fixed at the released 45, threshold chosen on val
(195 multiple-choice items; held-out 307):

| step 1 | t | val S | held-out acc | $/1K | held-out S |
|---|---|---|---|---|---|
| jev-1.14 (released) | 0.85 | 80.92 | 0.857 | 1.127 | 80.03 |
| d1.3-ultra alone | 0.50 | 81.77 | 0.851 | 1.062 | 79.74 |
| jev and d1.3-ultra agree | 0.50 | 81.37 | 0.862 | 1.111 | 80.50 |
| mean of jev's and d1.3-ultra's probabilities | 0.60 | 81.41 | 0.862 | 1.103 | 80.52 |

d1.3-ultra alone is best on val but does not hold on held-out (-0.29). Combining jev and d1.3-ultra gains on both
splits (+0.45-0.49 val, +0.47-0.49 held-out). Caveat: the probability-mean variant was added after the single-model
held-out numbers were seen, and val has only 195 multiple-choice items. Other pairs (jev with pplx-decider, bison-1,
microsoft) gain at most +0.3 on held-out.

## 2026-12-03: Prakani Router 1.1 on RouterArena (approved ~$0.15; spent $0.12)

Change from 1.0, chosen on our val split above: step 1 asks both jev-1.14 and liquid/d1.3-ultra and averages their
option probabilities; jev answers when the top averaged option is jev's own choice with averaged probability >= 0.60
(otherwise the router decides, as before). d1.3-ultra never answers: it reports 0 output tokens, and RouterArena's
evaluator counts a generation only with positive output tokens (a first run where d1.3-ultra answered its 75 winning
queries had them all scored abnormal; output tokens were not altered). On our data this jev-answers variant equals
the plain average (val 81.39 vs 81.41, held-out 80.52 vs 80.52; runs/decision_select_jev_answers.txt). Every
decision-model call that does not answer is in router_usage; d1.3-ultra is priced at its published $0.042/M input
(model_profiles.yaml). The router (ridges, d3-mini adapter, cost weight 45) is unchanged.

Spend: d1.3-ultra on every lettered query (full 5,919 calls, robustness 280) $0.077; 77 new answers $0.044.

| RouterArena full (local evaluator) | acc | $/1K | score | robustness |
|---|---|---|---|---|
| Prakani Router 1.0 (official #294) | 0.8127 | 0.7366 | 77.36 | 0.7619 |
| Prakani Router 1.1 | 0.8139 | 0.6493 | **77.69** | 0.8119 |

jev now answers 4,758 queries (1.0: 3,986); gemini-3.8 3,118 (3,851). Cost: answers $4.626, router calls $0.829.
0 abnormal; checks passed. Files: runs/ra_{full,rob}_v3_*.

## 2026-12-03: accuracy levers for 1.1 (approved: free tests + ~$1 smoke; spent $0.25)

Where 1.1 loses accuracy on our val + held-out (eval/acc_breakdown.py; 1,291 items): router 0.866, oracle over the
four arms and the decision step 0.924, gemini alone 0.875. Largest loss: hard items (21% of items) router 0.684,
gemini alone 0.720, oracle 0.796 (2.4 of the 5.8 points lost); multiple choice 1.0, labels 0.85, math 0.77.

- B, multiple-choice vote (eval/mcq_vote.py, runs/mcq_vote.txt): when the routed model's letter differs from an
  option both decision models agree on, return jev's letter. The routed model (mostly gemini) is usually right in
  those cases: held-out 80.41 at the val-chosen t2 0.5 vs 80.52 without. Rejected.
- C, d3-flash back in the router with its cost (eval/flash_recheck.py, runs/flash_recheck.txt): val 81.20 vs 81.39,
  held-out 80.39 vs 80.71. Rejected.
- A, more gemini-3.8 reasoning on hard items: 30 hard train items (runs/gemini_low_smoke_ids.txt). minimal 25/30,
  $0.0058/item; low 25/30 (identical per item), $0.0056; medium 25/30 (one gained, one lost), $0.0110. More
  reasoning does not raise gemini-3.8's accuracy here. Rejected; spend $0.25.
- No model already labelled in our pool files beats gemini-3.8 on the eval hard items (gpt-6-luna@low 0.43,
  gpt-5.6-luna@low 0.46, haiku-5.5 0.42, v4.1 0.50, gemma 0.51 vs gemini 0.72).

## 2026-12-03: inkling-2-small smoke test (approved, cap $0.30; spent $0.12)

Question: is thinkingmachines/inkling-2-small (not in RouterArena's price table; OpenRouter list $0.15 in / $0.50 out
per M) worth labelling as a fifth arm? Reasoning cannot be disabled on any endpoint ("Reasoning is mandatory"), so it
runs with effort minimal (PrimeIntellect fp4, flex first). Items: the 30 hard train items of the gemini escalation
test plus 200 random val items (`runs/inkling2s_smoke_ids.txt`). 230 ok, 3 cut at 32,768 tokens. Output:
`runs/inkling2s_smoke.txt`.

| items | v4-flash | gemma-4-31b | v4.1-flash | gemini-3.8-flash | inkling-2-small |
|---|---|---|---|---|---|
| 30 hard: acc / $ per 1K | 0.633 / 0.19 | 0.700 / 0.54 | 0.667 / 1.40 | 0.833 / 5.83 | 0.833 / 2.19 |
| 200 val: acc / $ per 1K | 0.753 / 0.08 | 0.759 / 0.23 | 0.773 / 0.48 | 0.869 / 2.33 | 0.803 / 0.89 |

Weak on chess (0.44 vs gemini 0.78) and short answer (0.75 vs 0.88); on par with gemini on math, mcq and label.
Cost-aware oracle on the 200 val items (perfect knowledge, upper bound): adding it raises S from 86.68 to 87.25 at lam
45, picked on 4% of items. Next: the staged check below.

## 2026-12-03: inkling-2-small as a fifth arm, staged check (approved ~$1; spent $0.58)

Rule set before running: continue to full labelling only if the fifth arm raises held-out S by >= 0.3, with threshold
and lam chosen on val. Labelled on all val and held-out items (1,291; 0 failed). inkling's P(correct) and cost come
from embedding ridges fitted on val (out-of-fold on val, all of val for held-out); 4 arms unchanged
(`eval/inkling_arm.py`, output `runs/inkling_arm.txt`).

| router | val S | held-out acc | $/1K | held-out S | inkling routed |
|---|---|---|---|---|---|
| 1.1 (emb + d3-mini, 4 arms) | **81.39** | 0.861 | 0.967 | **80.71** | |
| 1.1 + inkling (ridge) | 80.41 | 0.852 | 1.050 | 79.83 | 48% |
| ridge only, 4 arms | 80.73 | 0.846 | 0.740 | 80.07 | |
| ridge only, 4 arms + inkling | 80.36 | 0.867 | 1.398 | 80.34 | 40% |

Val prefers the 4 arms in both comparisons; mixed into 1.1 it loses 0.9 on held-out. inkling is routed far more than
the oracle's 4%: its predicted P is too optimistic for its cost (its typical-item accuracy is 0.80 vs gemini 0.87).
Decision: negative; inkling-2-small is not added and the train items are not labelled. Total spent on inkling-2-small
$0.70.

## 2026-12-03: lite router on vllm-sr/d3-edge (0.59B), for the Harness (local only, no spend)

Goal: a router light enough for the Harness: one small vllm-sr decision model, no embedding model, no Decisions-API
call. d3-edge LoRA trained with 1.1's recipe (`train/train_router.py --base /models/d3-edge`, 2 epochs, best val loss
0.424 at step 500 vs d3-mini 0.411; 21 min on a shared RTX PRO 6000). Evaluation `eval/edge_select.py` (cost weight
chosen on val), output `runs/edge_select.txt`. Per-arm cost without an embedder: ridge on length features, or on
TF-IDF word + char n-grams.

| router | val S | held-out acc | $/1K | held-out S | gemini share |
|---|---|---|---|---|---|
| 1.1 (emb + d3-mini + jev~~d1.3 API) | 81.39 | 0.861 | 0.967 | **80.71** | 36% |
| emb + d3-mini, no decision API | 80.69 | 0.855 | 1.257 | 79.67 | 40% |
| d3-mini alone, length cost | 79.65 | 0.850 | 1.617 | 78.60 | 36% |
| d3-edge alone, length cost | 79.15 | 0.874 | 2.952 | 78.68 | 90% |
| d3-edge alone, TF-IDF cost | 79.52 | 0.873 | 2.619 | 78.97 | 84% |
| d3-edge + emb ridge | 80.75 | 0.836 | 0.826 | 79.06 | 32% |
| always gemini-3.8-flash (no router) | 78.83 | 0.880 | 3.010 | 79.01 | 100% |

Finding: without the decision step, a router on one small model does not beat always sending to gemini on our data
(d3-edge alone 78.97 vs 79.01); val picks a small cost weight and routes 84-90% to gemini. 1.1's margin comes mostly
from the multiple-choice decision step (+1.0) and the embedding ridges.

Follow-up, same day: d3-edge zero-shot as the multiple-choice decision step (`callers/d3_answer.py`, local, 2,742
multiple-choice / label items, LoRA off). Accuracy on our multiple-choice items: val 0.446, held-out 0.430 (jev 0.723 /
0.834, d1.3-ultra 0.774 / 0.834); at confidence >= 0.9 it takes 18-20% at 0.92-0.93. Inside the lite router the step
is chosen at t 0.9 on val and lowers held-out S (78.71 vs 78.97 without it). Negative: d3-edge is too weak to answer
multiple choice itself.

CPU check (`eval/edge_cpu_bench.py`, output `runs/edge_cpu_bench.txt`): d3-edge + merged LoRA on CPU without the GPU
kernels (as a CPU-only install would be), 100 held-out queries one at a time (median 94 tokens): median 7.2 s at 4
threads, 4.0 s at 8 (p90 19 s / 10 s); 2.6 GB peak memory; predictions match the GPU ones (max difference 0.005).
The linear-attention layers fall back to the reference PyTorch implementation, and each of the 4 arm questions is a
separate forward pass. Not usable per request on CPU as is.

## 2026-12-03: lite router on vllm-sr/vela3.1-pico-150m (153M encoder), for the Harness (local only, no spend)

d3-edge is too slow on CPU, so the lite router uses the smallest vllm-sr model built for CPU. One encoder pass per
query (mean-pooled last hidden state), no decision API. Outputs: `runs/edge_select.txt`, `runs/vela_curve.txt`,
`runs/vela_cpu_bench.txt`, `runs/vela_int8_check.txt`.

- Frozen encoder + ridges (score and cost per arm, fitted on train; `eval/vela_embed.py`): val S 79.89, held-out acc
  0.830 at $0.638/1K, S 79.07 (always gemini 79.01 at $3.01; embeddinggemma ridge 78.81; d3-edge 78.97).
- Fine-tuned encoder + heads (`train/train_vela.py`, 4 epochs, best val loss 0.417 at step 500 vs d3-mini 0.411 and
  d3-edge 0.424; 7 min): held-out S 78.26 (own cost head) / 78.34 (ridge cost) / 78.72 (mixed with the frozen ridge).
  Not better than the frozen ridge; with 1.1's jev~~d1.3 step it reaches 79.91 (1.1: 80.71).
- Accuracy vs cost (frozen ridge, held-out): lam 5 acc 0.873 $2.65; lam 40 acc 0.840 $0.95; lam 90 acc 0.830 $0.63;
  lam 200 acc 0.796 $0.27.
- CPU, one query at a time (median 97 tokens): fp32 PyTorch 99 ms median at 4 threads (p90 370 ms); the package's
  int8 ONNX encoder 54 ms (p90 239 ms), 65 ms at 2 threads. int8 vs fp32 embeddings: cosine median 0.9985; same
  routing pick on 88% of held-out items with the same accuracy and cost (lam 90: 0.829 / $0.59 vs 0.830 / $0.63).

Proposed (pending the user): the lite router is the frozen vela3.1-pico-150m encoder (int8 ONNX) + 8 ridge heads; the cost weight is set
by the Harness's accuracy / cost preference.

Follow-up, same day: the fine-tuned pico overfits (train BCE 0.275 vs held-out 0.427; val loss rises after step 500).
Fixes tried (`train/train_vela.py --aug [--freeze-layers 12]`): a fresh label-preserving rendering of each training
item per step (option shuffle, drop one wrong option, context crop, 10% word dropout, generic wrappers of our own),
and freezing the embeddings + lower 12 of 24 layers. Output `runs/vela_aug_curve.txt` (cost weight chosen on val;
"acc at <= $x": best held-out accuracy within that cost).

| router | train / held-out BCE | held-out pair acc | held-out acc, $/1K, S | acc at <= $0.65 / $1.00 / $1.65 |
|---|---|---|---|---|
| frozen + ridges | 0.416 / 0.423 | 0.701 | 0.830, 0.63, 79.09 | 0.834 / 0.840 / 0.853 |
| fine-tuned | 0.275 / 0.427 | 0.712 | 0.845, 1.61, 78.27 | 0.818 / 0.836 / 0.845 |
| fine-tuned + aug | 0.300 / 0.434 | 0.702 | 0.848, 1.26, 79.09 | 0.815 / 0.843 / 0.849 |
| fine-tuned + aug + freeze 12 | 0.371 / **0.403** | **0.723** | 0.837, 0.72, **79.43** | 0.828 / **0.847** / **0.856** |

Augmentation alone barely narrows the gap; with the lower half frozen the gap drops from 0.15 to 0.03 and it is the
best lite router (+0.34 S over the frozen ridge, within noise on 732 items). Same size and speed at inference.

Packaged, same day (user approved the ONNX export): `train/export_vela.py` puts the fine-tuned + aug + freeze-12
encoder, mean pool and both heads in one ONNX graph (ids -> P(correct), cost per arm) and quantises it the way the
vela package's own int8 file is made (dynamic int8, MLP down projections kept fp32; heads fp32). Checked against the
GPU predictions (lam 70.8, chosen on val); the int8 variant was chosen on val agreement:

| file | same pick as GPU, val / held-out | held-out acc, $/1K, S (own val lam) | CPU median / p90, 4 threads |
|---|---|---|---|
| fp32 ONNX | 0.982 / 0.990 | 0.836, 0.72, 79.31 | 71 / 471 ms |
| int8 per-tensor | 0.882 / 0.852 | 0.838, 0.93, 79.00 | 50 / 350 ms |
| int8 per-channel | 0.531 / 0.488 | 0.834, 0.84, 78.87 | 51 / 349 ms |
| **int8 per-channel, 7-bit (shipped)** | **0.945 / 0.925** | 0.843, 0.81, 79.64 | 51 / 349 ms |

(8-bit per-channel weights break down on x86 int8 kernels; 7-bit avoids the saturation.) Package
`hf/prakani-lite-router-0.1/` (204 MB; ONNX git-ignored): `router_int8.onnx`, `tokenizer.json` (plain `tokenizers`
gives the same ids as training on all 1,291 val/held-out queries), `router.json` (arms, OpenRouter endpoints and
reasoning settings from `callers/pool.py`, presets), `router.py` (onnxruntime + tokenizers + numpy only; smoke-tested
in a clean python:3.11-slim), README. Presets on held-out: quality lam 10: 0.882 at $2.82/1K; balanced lam 63.1: 0.843
at $0.81; cheap lam 200: 0.799 at $0.39.

Quantisation fixed, 2026-12-03/04 (`train/quant_vela.py`, supersedes `export_vela.py`; reports
`runs/quant_sweep1.txt`, `quant_sweep2_mixed.txt`, `quant_sweep3_weightonly.txt`, `runs/quant_vela4.log`). Neither
the vela package nor the vllm-sr tooling publishes an int8 recipe: the package's `encoder_q8_xdown.onnx` is dynamic
int8 with the down projections in fp32, and the vllm-sr exports ship fp32 / fp16 (heads, mean pool and RoPE kept
fp32) and serve CPUs in fp32 or native bf16. Our CPU (Ryzen 9 5900X) is AVX2 without VNNI, where U8S8 int8 saturates.
All measured against our fp32 ONNX (not the GPU bf16 preds), cost weight 70.8 (fp32's val choice); "clear" = fp32's
best arm ahead of the runner-up by > 0.02 in P - lam * cost (47% of queries).

| int8 variant | same pick, val / held-out | clear picks, val / held-out | median ms (4 thr) |
|---|---|---|---|
| dyn U8S8 per-tensor | 0.889 / 0.857 | | 51 |
| **dyn U8S8 per-channel 7-bit (shipped)** | 0.945 / 0.932 | **1.000 / 0.997** | **51** |
| dyn U8U8 per-tensor / per-channel | 0.943 / 0.921, 0.934 / 0.928 | 0.996 / 1.000 | 56-60 |
| static QDQ minmax (300 train queries), U8S8 / U8U8 | 0.741 / 0.801, 0.750 / 0.813 | | 57-60 |
| static percentile | out of memory | | |
| + 2-8 most sensitive layers in fp32 | 0.945-0.966 / 0.926-0.948 | | 49-58 |
| weight-only int8 (MatMulNBits) block 32 / 128 / int8 compute | 0.980-0.987 / 0.978-0.995 | 1.000 / 1.000 | 94-154 |
| weight-only int4 block 32 | 0.835 / 0.844 | 0.973 / 0.963 | 65 |

Per-layer sensitivity is flat (layer 14 highest, mostly in the cost head); by type up_proj, v_proj, gate_proj worst:
the error is activation quantisation spread over the encoder. Weight-only removes it but MLAS's 8-bit kernel is
slower than fp32 on AVX2. Shipped: fp32 (exact) + dyn U8S8 per-channel 7-bit, chosen as the fastest variant with
>= 99.5% of fp32's clear val picks; its flips are near-ties (held-out acc / $ at lam 70.8: 0.840 / $0.73 vs fp32
0.836 / $0.72). `eval/lite_bench.py` (200 held-out queries): fp32 175 / 106 / 69 ms at 1 / 2 / 4 threads, ~870 MB;
int8 108 / 61 / 46 ms, ~355 MB. Package gains `infer_fp32.py` / `infer_int8.py` (standalone CLI, JSON out);
smoke-tested in a clean python:3.11-slim.

## 2026-12-04: gemini-4-hydrogen as a hard-item arm, smoke (approved, cap $3; spent $0.91)

Question: can a stronger arm for the hardest ~20% lift accuracy toward 0.90 (held-out: gemini-3.8-flash alone 0.880,
oracle over the 4 arms 0.927)? Rule set before running: label it fully only if it clearly beats gemini-3.8-flash on
hard items. gemini-4-hydrogen (google-ai-studio/flex, effort minimal, priced $1.5 in / $7.5 out per M) on the 230
inkling smoke items (`runs/inkling2s_smoke_ids.txt`: 30 hard train items + 200 val). 230 ok, none cut. Log:
`runs/hydrogen_smoke.log`.

| items | v4-flash | gemma-4-31b | v4.1-flash | gemini-3.8-flash | gemini-4-hydrogen |
|---|---|---|---|---|---|
| 30 hard: acc / $ per 1K | 0.633 / 0.19 | 0.700 / 0.54 | 0.667 / 1.40 | 0.833 / 5.83 | 0.767 / 13.15 |
| 200 val: acc / $ per 1K | 0.753 / 0.08 | 0.759 / 0.23 | 0.773 / 0.48 | 0.869 / 2.33 | 0.859 / 7.10 |

Hydrogen is right on 0 of gemini's 5 hard misses and 4 of its 27 val misses; the 4-arm oracle moves 0.900 -> 0.900
(hard) and 0.919 -> 0.924 (val). The earlier 21-item hard smoke (0.857 vs 0.762) did not hold up. Decision:
negative; hydrogen is not labelled further.

## 2026-12-10: 1.2 phase 0, 1.1 at RouterArena's 2026-12-08 prices (local only, no spend)

RouterArena re-prices every router on OpenRouter's 2026-12-08 table (#304; ranking PR #305, where 1.1 is #3 at 77.68).
Our stored arm costs are the 2026-11-16 table (recomputed from tokens: exact). New table: v4-flash +17%, v4.1-flash
+21%, gemma +1%, gemini-3.8 unchanged; decision-model and local router prices unchanged. `eval/reprice_check.py`,
output `runs/reprice_check_1208.txt` (held-out 732):

| 1.1 (jev~~d1.3 step, emb + d3-mini) | val S | held-out acc | $/1K | held-out S |
|---|---|---|---|---|
| released (t 0.60, lam 45), old prices | 81.39 | 0.862 | 1.104 | 80.52 |
| released (t 0.60, lam 45), new prices | 81.23 | 0.862 | 1.123 | 80.48 |
| t, lam chosen on val, new prices (t 0.60, lam 50.1) | 81.36 | 0.861 | 0.971 | 80.70 |

The new prices move ~4% of picks from v4.1 to gemma and change S by -0.04 (fixed) / -0.01 (re-chosen). The val-chosen
lam is 50, not the released 45 (+0.2 held-out): taken into 1.2. Gemini is still ~92% of RouterArena spend.

## 2026-12-10: 1.2 phase 1, cheap arms newly priced by RouterArena, smoke (declared before calls; approved, cap $1.50)

Question: is there an arm that can take part of gemini-3.8's share (37% of RouterArena queries, ~92% of spend) or
v4.1's, at a fraction of the cost? Candidates are models newly priced in RouterArena's 2026-12-08 table (or, hy4-flash,
smoke-screened on 41 items on 2026-12-02), chosen from the table, not from other submissions; some appear in other
teams' pools, which does not enter any decision here: each is judged only on our items. RouterArena prices (USD/M
in/out): deepseek/deepseek-v4.1-flash-1017 0.15/0.60 (fp8 endpoints as our v4.1 arm), nvidia/nemotron-3.5-lightning
0.06/0.20 (deepinfra/bf16), inclusionai/ling-3.0-flash 0.021/0.063 (antdigital/fp8), tencent/hy4-flash 0.07/0.281
(tencent/fp8); reasoning off where allowed. Items: the 230 inkling smoke items (`runs/inkling2s_smoke_ids.txt`, 30
hard train + 200 val), where the 4 arms are labelled. Dropped before running: gemini-3.8@low (tested 2026-12-03,
identical to minimal on 30 hard items) and sionic-ai/jev-omni (priced in RouterArena as a team's self-hosted model;
not on OpenRouter).
Rule, set before running: a candidate goes to a staged check (val + held-out labelling, ridges, as inkling-2-small)
only if, on the 200 val items, adding it to the 4 arms raises the cost-aware oracle S at lam 50 by >= 0.5, and its
own val accuracy is >= 0.75.

Correction (2026-12-11, after the run): diffing the two price tables shows ling-3.0-flash was already priced on
2026-11-16; only v4.1-1017, nemotron-3.5-lightning and hy4-flash are new on 2026-12-08. No result changes.

Smoke result (`eval/arm_smoke.py`, `runs/phase1_smoke.txt`, log `runs/phase1_smoke.log`; 230/230 ok for each; actual
spend $0.13). Every arm priced at the 2026-12-08 table:

| arm | 30 hard: acc / $ per 1K | 200 val: acc / $ per 1K | oracle S at lam 50, + this arm (4 arms: 86.63) |
|---|---|---|---|
| v4-flash | 0.633 / 0.22 | 0.753 / 0.10 | |
| gemma-4-31b | 0.700 / 0.54 | 0.759 / 0.23 | |
| v4.1-flash | 0.667 / 1.72 | 0.773 / 0.59 | |
| gemini-3.8-flash | 0.833 / 5.83 | 0.869 / 2.33 | |
| v4.1-flash-1017 | 0.667 / 0.91 | 0.764 / 0.36 | 87.00 (+0.37), picked 4% |
| nemotron-3.5-lightning | 0.367 / 0.52 | 0.649 / 0.12 | 86.70 (+0.07) |
| ling-3.0-flash | 0.467 / 0.19 | 0.724 / 0.06 | 87.44 (+0.81), picked 74% |
| hy4-flash | 0.567 / 0.40 | 0.733 / 0.12 | 86.92 (+0.29) |

Decision by the declared rule: none goes on. ling-3.0-flash has the largest oracle gain but fails the accuracy gate
(0.724 < 0.75); v4.1-1017 passes accuracy but not the gain (+0.37). (Oracle gains overstate what a router realises:
inkling-2-small's +0.57 became -0.9 held-out.)

Observation: v4.1-flash-1017 agrees with v4.1-flash on 90.9% of the 230 items (164 both right, 11 only v4.1, 9 only
1017), the same as v4-flash's run-to-run agreement (89.8%, 500 items), with similar output length (median 134 vs 145
tokens): it behaves as the same model at a lower RouterArena price (DeepSeek's own 0.15/0.60 vs the host median
0.2425/1.035 for v4.1). Follow-up, declared now (no spend): swap, not add. 1.1's router with the v4.1 arm billed at
1017's price (its labelled tokens, d3's v4.1 predictions unchanged), t and lam chosen on val, held-out reported
(`eval/reprice_check.py --price-as`). Taken into 1.2 if val S rises; the held-out number is reported either way.

Swap result (`runs/reprice_check_1017.txt`; 2026-12-08 prices, v4.1 billed at 1017's price):

| 1.1 with the v4.1 arm at 1017's price | val S | held-out acc | $/1K | held-out S |
|---|---|---|---|---|
| t 0.60, lam 45 | 81.41 (v4.1 price: 81.23) | 0.858 | 1.091 | 80.22 (80.48) |
| t, lam chosen on val (t 0.60, lam 70.8) | 81.49 (v4.1 price: 81.36) | 0.849 | 0.751 | 80.25 (80.70) |

Val rises by +0.13 / +0.18, so the declared rule ("taken if val S rises") is met, but held-out falls by 0.45 / 0.26:
the cheaper v4.1 draws picks from gemma and gemini (v4.1 share 16% -> 24-28%), and on held-out those picks lose more
accuracy than they save. The rule set no margin; the val gain is smaller than the val/held-out gaps seen before (d1.3
alone: +0.4 val, -0.3 held-out, rejected). Decision: pending the user.

## 2026-12-11: 1.2 accuracy, agreement cascade (declared before running; local only, no spend)

Cost-weight sweep first (1.1 at 2026-12-08 prices, t 0.60): accuracy can be bought with the current arms but S falls.
Held-out: lam 0 acc 0.885 / $2.82 / S 79.64; lam 50 acc 0.861 / $0.97 / S 80.70; jev + gemini on everything else
0.883 / $2.76 / S 79.51; oracle 0.928. Accuracy only helps if it comes without gemini's cost.

Question: is agreement between cheap arms' answers a better "send to gemini" signal than the question-only router?
All four arms are labelled on val and held-out, so this is simulated from existing answers (`extracted`). After step 1
(unchanged), two cheap arms (v4-flash and gemma; also v4-flash and v4.1) both answer. If their normalised extracted
answers match, return one of them; otherwise return gemini-3.8's answer. Paid: both cheap arms always, gemini on
disagreement, no emb/d3 router call. Variants: (a) pure agreement cascade; (b) the 1.1 router, but a pick of a cheap
arm escalates to gemini when the pair disagrees. Translation (graded continuously, free text) never counts as
agreeing. Chosen on val S, held-out reported. Rule: take it into 1.2 only if held-out S beats 1.1 at lam 50 (80.70)
by >= 0.3 with val agreeing. `eval/agree_cascade.py`, `runs/agree_cascade.txt`.

Result (a), (b) (`runs/agree_cascade.txt`): both fail. Held-out S: (a) 78.21-79.53, gemini on 33-38%; (b) 79.81 /
80.36 vs 80.70. The signal is real (v4-flash + gemma agree on 62% of non-step-1 held-out items, 0.906 correct when
they do; on disagreements gemini 0.691 vs v4-flash 0.281) but escalating every disagreement costs too much.
Added before running (c): the reverse. The 1.1 router picks (lam chosen on val); when it picks gemini (or, variant
c2, gemini or v4.1), v4-flash and gemma answer first and their agreed answer is returned, otherwise the pick's. Paid:
router, both cheap arms on those items, the pick only on disagreement. Same rule (>= +0.3 held-out over 80.70).

Result (c): fails. lam 50.1 chosen on val for both variants; held-out acc 0.851 / $0.93 / S 80.04 (the pair answers
19% of items, or 29% with v4.1 included) vs 80.70. Agreement is right 0.906 of the time, but the router's gemini picks
are the items where gemini is worth its price, so replacing them costs 1 point of accuracy for ~$0.05 of savings.
(The last column of runs/agree_cascade.txt reads "to gemini" for every variant; for (c) it is the pair's share.)
Decision: no agreement cascade in 1.2.

## 2026-12-11: external review (gemini-review.md), free checks (declared before running; local only, no spend)

Two proposals from the review can be checked on our own data without calls (1.1 at 2026-12-08 prices, t and lam
chosen on val, held-out reported; baseline 1.1 re-chosen = held-out 80.70):
- R1, step 1 on label items too (yes/no, true/false and other fixed-label items; decisions already cached for them):
  the same jev~~d1.3 rule, threshold re-chosen on val. Variant: bison-1 as the third voter.
- R2, cost bias: the cost ridges predict log cost, so exp() gives a geometric mean that underestimates the mean.
  Report predicted vs actual mean cost per arm on held-out; fix by a per-arm factor (train mean actual / train mean
  predicted) and re-choose lam on val.
Rule: a change goes into 1.2 if held-out S rises by >= 0.3 with val agreeing; both together reported as well.
`eval/review_checks.py`, `runs/review_checks.txt`.

Result (`runs/review_checks.txt`):

| variant | val S | held-out acc | $/1K | held-out S | step 1 answers |
|---|---|---|---|---|---|
| 1.1 (step 1 on mcq), lam 50.1 | 81.36 | 0.8607 | 0.971 | 80.70 | 32% |
| + bison-1 voter | 81.05 | 0.8607 | 0.982 | 80.67 | 32% |
| **R1: step 1 on mcq + label** | **81.62** | 0.8648 | 0.904 | **81.19** | 47% |
| R1 + bison-1 voter | 81.29 | 0.8635 | 0.922 | 81.03 | 47% |
| R2 alone (cost factors), lam 56.2 | 81.33 | 0.8539 | 0.752 | 80.69 | 32% |
| R1 + R2, lam 56.2 | 81.59 | 0.8607 | 0.696 | 81.41 | 47% |

R1 meets the rule (+0.26 val, +0.49 held-out): label items answered by jev~~d1.3 are both more accurate and cheaper
than routing them. R2: the log-ridge underestimate is real (predicted / actual mean cost 0.79-0.83 on every arm) but
nearly uniform (train factors 1.20-1.27), so the cost weight absorbs it; alone it changes nothing (-0.03 val), and with
R1 val prefers R1 without it (81.62 vs 81.59), so R2 is not taken even though its held-out is higher. bison-1 as a
voter loses on both splits.
Open before R1 can ship: RouterArena queries carry no task tag, so the submission needs a generic detector for
fixed-label queries (explicit yes/no, true/false or listed labels), built and checked on our own items only, with
anything ambiguous falling back to the router. Its precision/recall on our items decides whether the simulated gain
survives.

## 2026-12-11: 1.2, label-question detector and cheap reasoning arms (declared before running; approved, cap $1.50)

(1) R1 needs a detector for fixed-label queries that works on query text alone (RouterArena gives no task tag). Built
and checked only on our items: a rule-based parser of explicit answer sets (yes/no[/maybe], true/false, "answer with
one of: ...", listed labels) that returns the option list for the decision API, or nothing. Measured on our val and
held-out items: precision (detected items that are really fixed-label with the parsed set matching the gold label
set) and recall on label items; then R1 is re-simulated using the detector instead of the task tag (val chooses t and
lam, held-out reported). Ships in 1.2 only if the detector-based R1 still meets the rule (>= +0.3 held-out over
80.70, val agreeing). Nothing about RouterArena queries is used to write or tune the rules.
(2) Cheap reasoning arms, smoke on the 230 phase-1 items (30 hard train + 200 val), as phase 1: deepseek-v4-flash@high
($0.11/$0.23, priced in the 12-08 table), gemma-4-31b-it with reasoning on (gemma-4-31b-it's price), deepseek-reasoner
($0.28/$0.42). Gate as phase 1: cost-aware oracle gain >= 0.5 at lam 50 and val accuracy >= 0.75, then a staged
check on val/held-out (separate approval). Cap $1.50 actual across the three; stop if the 20-item start of an arm
projects above its share.
Change before calls: deepseek-reasoner is DeepSeek's own API name and is not on OpenRouter, so it is replaced by
deepseek-v4.1-flash-1017@high (1017's price $0.15/$0.60; same endpoints as the 1017 arm). Arms: v4-flash@high (DS_V4
endpoints), 1017@high, gemma-4-31b-it@think (kt endpoint, reasoning enabled).

Result (1), detector (`submit/label_detect.py`, `eval/label_detect_check.py`, `runs/label_detect_check.txt`,
`eval/label_r1_detect.py`, `runs/label_r1_detect.txt`). Rule-based; refuses queries that ask for a list of answers,
code, or an extra answer outside the set ("... otherwise reply Ambiguous"). Development: tuned against our template and
8 instruction phrasings written for the check; 10 further phrasings were then written and evaluated once as a holdout.
- False positives: 1 of 14,919 non-label items (a bbeh short-answer item), 0 on math, chess, code, translation, mcq.
  Bare label items without an instruction: 1 of 188 detected (wrong set: falls to a wrong answer if jev is confident).
- Recall with the exact label set, val + held-out label items (188): our template and the 8 development phrasings 100%;
  holdout phrasings: 5 of 10 at 100%, 3 at 74% (only the yes/no items: lists of 3 or multi-word labels missed, safe:
  they go to the router), 1 at 0% ("Options: x | y | z", missed, safe), and 1 at 0% with a WRONG set ("Give your
  answer as yes, or no." -> ["as yes", "no"]). That last one was fixed after the holdout (leading "as/with/from/..."
  stripped), so it is no longer a clean holdout for that phrasing.
- R1 with the detector deciding eligibility (val chooses t, lam): our template 81.62 val / 81.19 held-out (= task
  tag); one random holdout phrasing per item 81.60 / 81.05 (+0.35 held-out over 80.70). Meets the rule.
Caveat: on RouterArena the gain depends on how many of its queries are fixed-label with an explicit answer set, which
we have not looked at and do not tune on; the effect is only known after the RouterArena run.
Decision: the detector goes into the 1.2 candidate (step 1 for lettered options, else for detected label sets).

Result (2), reasoning arms (`runs/reason_smoke20.log`, `runs/reason_smoke.log`, `runs/reason_smoke.txt`; 230 ok per
arm, 0 failed; spend $0.58 actual of the $1.50 cap):

| arm | 30 hard: acc / $ per 1K | 200 val: acc / $ per 1K | oracle S at lam 50 (4 arms 86.63) |
|---|---|---|---|
| gemini-3.8-flash (reference) | 0.833 / 5.83 | 0.869 / 2.33 | |
| gemma-4-31b-it@think | 0.767 / 2.20 | 0.829 / 0.97 | **87.43 (+0.80)**, picked on 2% |
| deepseek-v4-flash@high | 0.700 / 2.51 | 0.784 / 0.97 | 86.83 (+0.20) |
| deepseek-v4.1-flash-1017@high | 0.767 / 4.57 | 0.813 / 1.90 | 86.89 (+0.26) |

Gate: gemma-4-31b-it@think passes (+0.80, val acc 0.829); the two DeepSeek reasoning arms fail. Caveat from inkling
(+0.57 oracle, -0.9 in the staged check): the staged check is what decides. Next, pending approval: label
gemma@think on all val + held-out items (1,291, 200 cached; est. ~$0.8 actual) and run the inkling-style staged check
(ridges fitted on val for the new arm; rule >= +0.3 held-out S, val agreeing), on top of the R1 candidate.

Follow-ups (2026-12-11): the detector now returns labels in the query's own spelling ("Yes", "True"), so step 1's
answer can be given in that surface form; detection and recall unchanged (`runs/label_detect_check.txt`). Reasoning
arms pre-flight check (after the fact, from the caches): reasoning tokens > 0 on 230/230 for all three; one provider
each (gemma KT, v4-flash@high Baidu, 1017@high DeepInfra); answers cut at 32K tokens: gemma 0, v4-flash@high 10,
1017@high 13. Router truncation: 30 of 1,291 val + held-out items (2.3%) reach d3-mini's 1,536-token cap, so
head + tail truncation is low priority.

## 2026-12-11: 1.2 staged checks, gemma-4-31b-it@think and ling-3.0-flash as fifth arms (declared before calls; approved, caps $1.20 and $0.20)

Label both on all val + held-out items (1,291; `runs/valheld_ids.txt`; callers/pool.py, settings as in the smoke
tests). Check as inkling's (`eval/extra_arm.py`, `runs/extra_arm_<arm>.txt`): the new arm's P(correct) and cost come
from embedding ridges fitted on val (out-of-fold GroupKFold 5 on val, all of val for held-out); the 4 arms unchanged;
step 1 = the 1.2 candidate (jev~~d1.3 on lettered options and on label items); prices 2026-12-08; t and lam chosen on
val, held-out reported. Base = the same router without the fifth arm. Rule: keep an arm if held-out S rises by
>= 0.3 with val agreeing. ling (failed phase 1's standalone accuracy gate; checked here on routed S at the user's
request) is tested after gemma, both alone and alongside gemma if gemma is kept.

## 2026-12-11: step-1 confidence as router features (declared before running; local only, no spend)

From the review: lettered / label items that step 1 does not answer already have jev's and d1.3-ultra's option
probabilities, paid for. Add them to the embedding ridge's input (top probability of each, of the average, margin of
the average, entropy, jev/d1.3 agreement, an indicator; zeros for other items), fitted on train as before; P(correct) =
mean of this ridge and d3-mini. On top of the 1.2 candidate (R1, 4 arms, 2026-12-08 prices), t and lam chosen on val,
held-out reported. Rule: >= +0.3 held-out S with val agreeing. `eval/step1_features.py`, `runs/step1_features.txt`.
Result (`runs/step1_features.txt`): fails. Val 81.64 vs 81.62 (+0.02, lam moves 50 -> 79), held-out 80.95 vs 81.19
(-0.24). The ridge does not get more out of the decision models' confidence than step 1's threshold already uses.

Result (`runs/extra_arm.txt`; labelled 1,291/1,291 each, 0 failed; spend gemma@think ~$0.98 new, ling $0.085):

| router (step 1 = R1) | val S | held-out acc | $/1K | held-out S | new arm routed |
|---|---|---|---|---|---|
| **1.2 candidate, 4 arms** | **81.62** | 0.8648 | 0.904 | **81.19** | |
| + gemma@think | 81.34 | 0.8715 | 1.319 | 80.82 | 51% |
| + ling-3.0-flash | 81.02 | 0.8456 | 0.654 | 80.29 | 41% |
| + both | 81.02 | 0.8676 | 1.221 | 80.71 | 44% / 13% |
| ridge only, 4 arms | 81.05 | 0.8499 | 0.673 | 80.59 | |
| ridge only, + gemma@think | 80.56 | 0.8823 | 1.298 | 81.71 | 45% |
| ridge only, + ling | 80.77 | 0.8415 | 0.767 | 79.65 | 35% |

Both fail the rule. Val prefers the 4 arms in every comparison. Like inkling, each new arm is routed far more often than
the oracle's 2% (gemma@think 51%, ling 41%): a val-fitted ridge cannot tell where a model that is a bit better on
average is actually the better choice, so it takes over gemma's / gemini's share and cost rises (gemma@think) or
accuracy falls (ling). The ridge-only held-out gain for gemma@think (+1.12) is not supported by val (-0.49) and is not
used. Caveat: a fully trained fifth arm (train items labelled, d3-mini retrained) is not tested here; it would cost
~$3.5 to label the train items for gemma@think. Decision: no fifth arm in 1.2.

## 2026-12-11: 1.3 phase B1, mid-tier models smoke (declared before calls; approved, cap $1.50 with B2)

Plan in docs/PLAN.md. google/gemini-3.1-flash-lite (google-ai-studio/flex, reasoning off; RouterArena $0.25/$1.50),
openai/gpt-5-mini (azure, the only endpoint, effort minimal; $0.25/$2.00), deepseek/deepseek-v4-pro (baidu,
streamlake or deepinfra fp8, reasoning off; $1.30/$2.60) on the 230 phase-1 items; 20-item start first. Gate as
phase 1 (oracle gain >= 0.5 at lam 50, val acc >= 0.75). qwen/qwen3-coder-next is a code-only arm, so it moves to
phase D, where all arms are labelled on the 594 LiveCodeBench items (running the 4 base arms on 95 code items here
would spend B's budget on labels D repeats).

## 2026-12-11: 1.3 phase B2, pplx-decider-v1.3 question features (declared before calls; in B's $1.50 cap)

One Decisions API call per item (`callers/decider_features.py`): four choice questions about the query (task kind,
difficulty, recall vs short vs long reasoning, "would a small fast model get it right"), written for this project.
Labelled on all 5,587 router items (train, val, held-out), 20-item start first. Priced at RouterArena's $0.02/M input.
Test (`eval/decider_router.py`): (a) the probabilities (17 values) added to the embedding ridge's input, P = mean with
d3-mini, as the step-1 feature test; (b) d3-mini replaced: P = ridge on embedding + features alone, router cost =
embedding + pplx call instead of embedding + d3-mini. On the 1.2 candidate (R1, 4 arms, 12-08 prices); t and lam on
val, held-out reported. Rule: >= +0.3 held-out S with val agreeing.

Result B1 (`runs/b1_smoke.txt`, logs `runs/b1_*.log`; 230 ok per arm, 0 failed; $0.33 actual):

| arm | 30 hard: acc / $ per 1K | 200 val: acc / $ per 1K | oracle S at lam 50 (4 arms 86.63) |
|---|---|---|---|
| gemini-3.1-flash-lite | 0.600 / 1.11 | 0.759 / 0.53 | 87.55 (+0.92), picked 4% |
| gpt-5-mini (minimal) | 0.500 / 1.24 | 0.683 / 0.49 | 87.07 (+0.44), picked 2% |
| deepseek-v4-pro | 0.633 / 2.18 | 0.753 / 1.08 | 87.60 (+0.97), picked 2% |
| all three | | | 89.05 (+2.42) |

Gate: gemini-3.1-flash-lite and deepseek-v4-pro pass (narrowly on val accuracy: 0.759, 0.753); gpt-5-mini fails.
Per the plan, the two go to phase D (train labels and a retrained router); no val-ridge staged check.

Result B2 (`eval/decider_router.py`, `runs/decider_router.txt`; 5,587/5,587 labelled, 0 failed; $0 actual on the
:free endpoint (the only one OpenRouter lists); RouterArena-priced $0.0116/1K vs $0.158/1K for emb + d3-mini on routed
items). The answers are informative: task kind matches our task on 97-100% of chess, label, math, mcq and translation
items; pplx "hard" items (21.5%) have v4-flash 0.424 vs gemini 0.788, "easy" (35.6%) 0.923 vs 0.947.

| router (step 1 = R1) | val S | held-out acc | $/1K | held-out S |
|---|---|---|---|---|
| 1.2 candidate (emb + d3-mini) | 81.62 | 0.8648 | 0.904 | 81.19 |
| (a) + pplx features, with d3-mini | 81.50 | 0.8593 | 0.849 | 80.88 |
| (b) no d3-mini: emb + pplx ridge (scale 3) | 81.67 | 0.8554 | 0.623 | 81.19 |
| (c) no d3-mini: emb ridge alone | 81.41 | 0.8499 | 0.591 | 80.84 |

The rule is not met (b: +0.05 val, +0.00 held-out), so 1.2 keeps d3-mini. Note for phase C/D: (b) matches d3-mini at
31% lower cost with no GPU model, and pplx features recover all of d3-mini's gain over the embedding ridge (+0.35
held-out); a learned router on embedding + pplx features is the d3-mini replacement to beat.

## 2026-12-11: Prakani Router 1.2 on RouterArena, phase A (declared before running; approved, cap $0.50)

1.2 = 1.1 + step 1 on detected fixed-label queries (`submit/label_detect.py`, shipped as
router_inference/router/prakani_label_detect.py; answer "\boxed{<label as the query writes it>}") + cost weight 50.1
with cost ridges re-fitted at the 2026-12-08 prices (`submit/route_arena.py --prices`). Everything else as 1.1.
Run in a separate RouterArena worktree at upstream 59dc9c7 (2026-12-08 price table), full + robustness, with the
local evaluator; the 1.1 checkout is not touched. New spend: decision calls on newly detected label queries and
answers for queries whose arm changed. A checkpoint: nothing is tuned on its result. Reported: accuracy, cost, score,
robustness, how many queries the label detector fired on and jev's share.

## 2026-12-11: 1.3 phase C, fine-tuned embeddinggemma-2 router (declared before running; local GPU, no spend)

`train/train_vela.py --st --base /models/embeddinggemma-2`: the embedding model 1.1 already calls (its pooled,
normalised "Classification" embedding) fine-tuned with two linear heads (P(correct) per arm, BCE on graded scores;
log cost per arm), same data and splits, best val loss kept. Variants: full fine-tune; lower half frozen + augmentation
(what fixed vela's overfitting). Evaluated in `eval/embft_router.py` on the 1.2 candidate (R1, 12-08 prices; costs
from the re-priced embedding ridges): P = fine-tuned model alone (router cost = one embedding pass, d3-mini dropped),
fine-tuned + pplx features, and mean with d3-mini. t and lam on val, held-out reported. Rule: >= +0.3 held-out S
with val agreeing.

## 2026-12-11: 1.3 phase D, labels for the B1 arms and the code set (declared before calls; approved, cap ~$6)

(1) gemini-3.1-flash-lite and deepseek-v4-pro on all 5,587 router items (train, val, held-out; 230 cached), same
settings as B1; caps $1.80 and $3.00 (estimates from B1's per-item spend: ~$1.5 and ~$2.8). (2) LiveCodeBench, 594
items: the 4 base arms (+ qwen3-coder-next and any kept B1 arm), 20-item start first to price it; run only within
what is left of the cap, otherwise stopped and reported. (3) d3-mini retrained with the new arms (and code if
labelled), then the same selection (val) and held-out report; one RouterArena run as 1.3 only if it beats 1.2 on
held-out by >= 0.3 with val agreeing.
Code start (20 LiveCodeBench items from runs/code_compare_ids.txt, graded in the sandbox; $0.08): pass / RouterArena
$ per 1K: v4-flash 16/20 / 0.14, gemma 17/20 / 0.63, v4.1 17/20 / 0.88, gemini-3.8 19/20 / 4.47, qwen3-coder-next
14/20 / 1.85. qwen3-coder-next is dropped (worse and dearer than v4-flash on code). Full code set: ~$1.9 for the 4
base arms (actual); labelled after the B1 arms are decided, for the final arms only.

Result D(1) (labels: 5,357 new per arm, 0 failed; flash-lite $1.49, v4-pro $2.84; `build/router_data_6arms.py` ->
data/router_s1h2_6arms.jsonl; `eval/six_arm_check.py`, `runs/six_arm_check.txt`). Held-out means: flash-lite
0.768 / $0.56 per 1K, v4-pro 0.745 / $1.08 (v4-flash 0.748 / 0.11, gemma 0.788 / 0.26, v4.1 0.799 / 0.70,
gemini-3.8 0.880 / 3.01): on the full sets neither is better than gemma, the smoke's 0.759 / 0.753 on 200 items held.
With ridges fitted on train the new arms are no longer over-routed (2-5%), but they add nothing:

| router | 4 arms: val / held-out S | 6 arms: val / held-out S |
|---|---|---|
| emb ridge | 81.41 / 80.84 | 81.86 / 80.82 |
| emb + pplx ridge | 81.53 / 81.35 | 81.50 / 81.35 |
| emb + pplx ridge, d3-mini mix | 81.09 / 81.21 | 80.75 / 80.60 |

(each arm alone: within +-0.1 of 4 arms). Decision: neither arm is added; d3-mini is not retrained for them (the oracle
gains came from a few items no router can find). Spend so far in D: $4.42 of ~$6.

Result A (RouterArena worktree `FrameByFrame/leaderboards/RouterArena-1.2`, branch prakani-router-1.2 at 59dc9c7;
logs `runs/ra12_*`). Routing: full gemini 87.2% / gemma 7.3% / v4.1 4.5% / v4-flash 1.0% of all queries before step 1.
Label detector fired on 141 of 8,400 full queries (1.7%; 282 decision calls, $0.003), 0 of the robustness queries.
Answers: jev 4,885 (1.1: 4,758), gemini 2,906 (3,118), gemma 453, v4.1 121, v4-flash 35; 23 new arm answers ($0.008).
Two fixes during the run, both from defects visible on our own data or in our own pipeline, not from RouterArena
labels: (1) the detector produced a one-letter label ("\boxed{s}" on one query; our own bbeh false positive had the
same "s"), so labels must have >= 2 characters (our items: false positives 1 -> 0 of 14,919, recall unchanged);
(2) `submit/jev_rows.py` treated earlier failed placeholder rows as answered, leaving 13 label answers abnormal; it now
skips only successful rows.

| RouterArena full, local evaluator, 2026-12-08 prices | acc | $/1K | score | robustness |
|---|---|---|---|---|
| 1.1 (maintainers' draft ranking, PR #305) | | | 77.68 | 0.812 |
| **1.2** | 0.8140 | 0.617 | **77.80** | 0.793 |

+0.12 against +0.5 to +0.7 on our held-out: the label detector covers 1.7% of RouterArena's queries against 15% of
ours. Robustness falls 0.81 -> 0.79 (not part of the score). Still below Liner v2 77.92 and DT-Router 78.30 as listed.
Phase C run note (2026-12-12): the first full fine-tune (batch 16, 3 epochs; best val score-loss 0.4244 at step 750,
d3-mini 0.411) trained but its checkpoint write failed on a full disk, so it was not evaluated. The trainer now writes
best.pt atomically whenever val improves and a resumable last.pt every 100 steps (--resume). Re-run on GPU 0 (96 GB)
with three variants in parallel, batch 32, 3 epochs: full fine-tune; augmentation + lower 12 of 24 layers frozen;
augmentation, full fine-tune. Same evaluation and rule as declared.

## 2026-12-12: frontier smoke, claude-sonnet-5.5 and gpt-6.1-sol (declared before calls; approved, cap $3.50)

Question: can a frontier model lift accuracy on hard queries far enough to matter (toward 90% overall)? Both priced
$2/$10 in the 2026-12-08 table. claude-sonnet-5.5 (anthropic endpoint, reasoning off), gpt-6.1-sol (openai endpoint,
effort minimal; off if allowed is not tried, OpenAI flagships usually require reasoning) on the 230 phase-1 items,
20-item start first. Gate: hard items clearly above gemini-3.8's 25/30 (27+), and oracle gain >= 0.5 at lam 50 on
val. Passing leads only to a proposal (full labels ~$25-30 per model), not to labelling.
Run note: sonnet-5.5 rejects reasoning off (mandatory) -> effort minimal, as gpt-6.1-sol.

Result (2026-12-12), frontier smoke: FAILED the declared gate; neither model is labelled. Spend $1.79 (sonnet $1.13,
gpt-6.1-sol $0.66), within the $3.50 cap.
  hard 30: gemini-3.8 0.833, sonnet-5.5 0.867 (26/30, gate 27+), gpt-6.1-sol 0.800.
  val 200: gemini-3.8 0.869 $2.33/1K, sonnet 0.829 $4.63/1K, gpt-6.1-sol 0.858 $2.51/1K.
  oracle at lam 50 on val: 4 arms 86.63; + sonnet +0.88 (picked 2%), + sol +0.42, + both +1.19.
  Neither dominates gemini: on val sonnet fixes 7 of gemini's 27 misses but misses 15 that gemini gets; of the 17
  val items no current arm answers, the two frontier models fix only 3. Their value is in a few items a router would
  have to single out, which the hydrogen and arm-scoring history says we can't do reliably.

Result (2026-12-12), Phase C embedding fine-tunes: none taken. Best val per variant (rule: beat 81.62 on val):
  full ft 81.39 (+pplx ridge); aug + freeze 12 81.57 (+emb ridge, held-out 81.28); aug full ft 81.55 (+pplx ridge).
  Val score-loss 0.436 / 0.446 / 0.438 against d3-mini's 0.411.

## 2026-12-12: toward 79, long-answer cost and dropping d3-mini (declared before running; $0, no API calls)

Finding behind it: gemini-3.8-flash is 79% of 1.2's RouterArena cost, 93% of that is output tokens, and its answers
are long-tailed (on our 5,607 items: 9% of answers over 2,048 tokens carry 48% of its cost, at accuracy 0.722 vs
0.871). The router's cost estimate is exp(ridge on log cost), which estimates a typical (geometric-mean) cost, not
the expected cost, so it under-prices queries likely to run long.
Variants of the cost estimate, all fitted on train:
  (1) current: exp(ridge on log cost) on the embedding;
  (2) + pplx-decider question features in the cost ridge;
  (3) mean-corrected: exp(mu(x) + sigma2(x)/2), sigma2 from a ridge on squared out-of-fold log residuals;
  (4) constant per-arm smearing factor mean(exp(residual));
  (5) (3) with the pplx features.
Each crossed with P(correct) = emb ridge + d3-mini (1.2) and emb + pplx ridge, no d3-mini (router cost = embedding +
pplx call). t and lam chosen on val; adopted only if val S beats the 1.2 candidate's 81.62; held-out reported.
Also reported: gemini share and cost on held-out.

Result (2026-12-12), long-answer cost: FAILED; nothing adopted. Spend $0. (runs/cost_tail.txt)
  The cost estimates did improve: gemini's held-out mean cost_hat $2.14 -> $2.69 (actual $3.01) with the mean
  correction, and correlation with actual cost 0.859 -> 0.913 with the pplx features. Routing did not: best val S
  81.67 (B2 with the current estimate) against 81.62; every variant within 0.1 on val, held-out 81.03-81.48.
  Why: the long answers are hard items (math 57%; omni_math, aime, bbeh, supergpqa_hard), and there gemini is the
  only good arm. On 113 val + held-out items where gemini writes > 2,048 tokens: gemini 0.743, gemma 0.460,
  v4.1-flash 0.425, v4-flash 0.336; even a per-item best of the cheaper arms reaches 0.628. Moving them off gemini
  costs as much accuracy as it saves cost.
  B2 (no d3-mini) is again level with 1.2: val +0.05, held-out 81.19 both (acc -0.9 pt, cost -31%). Not a step
  toward 79 either way.

## 2026-12-12: toward #1 (> 78.30), d3-mini only on close calls; ridges refitted on train + val ($0, declared)

(A) d3-mini is 12% of 1.2's RouterArena cost but is needed only when the cheap score is unsure. Route first with a
cheap P (emb ridge; or emb + pplx ridge); if the margin between the best and second-best arm's P - lam*cost is below
m, call d3-mini and route with P = mean(emb ridge, d3-mini) as in 1.2; router cost counts d3-mini (and pplx) only
where called. m, t, lam chosen on val; adopted only if val S beats 81.62.
(B) After the choice, refit the ridges on train + val (4,855 items instead of 4,296) and report held-out at the
chosen m, t, lam against the train-fitted version. Standard final refit; no choice made on held-out.

Result (2026-12-12), d3-mini on close calls: (A) PASSED the val rule; refit (B) not taken. Spend $0. (runs/d3_gate.txt)
  (A) cheap = emb ridge, d3-mini when the top-two margin < 0.03 (t 0.60, lam 70.8): val S 81.78 vs 81.62;
      held-out acc 0.8607 $0.636/1K S 81.59 vs 0.8648 $0.904/1K S 81.19. d3-mini is called on 39% of step-2 items.
  (A) with cheap = emb + pplx ridge: val 81.84, held-out 81.54 (d3-mini on 29%). Higher val by 0.06 but needs a second
      router model and call; within noise of the emb-only version. (The script's "B2" line repeats this row: it searched
      margins too; B2 proper is val 81.67 / held-out 81.19, logged earlier.)
  (B) refit on train + val at the chosen settings: held-out lower in every case (1.2 81.02, A 81.18), so the
      settings depend on train-fitted ridges; not taken.
  Projection to RouterArena from 1.2's run (acc 0.814, $0.617/1K) with held-out's changes (acc -0.4 pt, cost -30%):
  about 0.810 at $0.43-0.47/1K, S about 77.9-78.0. Short of 78.30 on its own.

## 2026-12-12: non-linear step-2 scorer; code items in step 2 (declared before running; user asked for both)

Two checks behind it: the router's training data has no code items (0 of 5,587; 594 LiveCodeBench items are built
and graded in the sandbox but were never labelled on the 4 arms), and on RouterArena 1.2 sent 83% of step-2 queries
to gemini against 37% on our held-out.
(1) $0. Per-arm gradient-boosted trees (HistGradientBoosting) for P(correct) and log cost, on: out-of-fold emb-ridge
predictions (score and log cost per arm; 5-fold on train, train-fitted for val/held-out), the 18 pplx-decider
probabilities, and log prompt length. Used (a) alone (router cost emb + pplx), (b) averaged with the emb ridge,
(c) as the cheap scorer in the close-call d3-mini rule. t, lam (and margin) chosen on val; adopted only if val S beats
the close-call router's 81.78.
(2) Cap $2.50. The 594 LiveCodeBench items (499 train, 95 held-out) on the 4 base arms (grading in the sandbox) and
pplx features (free). Pilot: 20 items $0.08 with qwen3-coder-next; per-1K RouterArena cost v4-flash 0.14, gemma 0.63,
v4.1 0.88, gemini 4.47, so ~$2 actual. Then embeddings and d3-mini predictions locally, and the router is rebuilt
with code in train and held-out (val has no code items, so held-out is reported with and without code).

Result (2026-12-12), non-linear step-2 scorer (1): NOT adopted under the rule (val below 81.78). $0. (runs/gbdt_router.txt)
  The trees predict better: held-out score MSE 0.1135 vs emb ridge 0.1239 and 1.2's P 0.1170; gemini log-cost corr
  0.917 vs 0.859. Routing on val does not follow: best val 81.45 ((b) mean(gbdt, emb ridge) + d3-mini on close calls)
  against the close-call router's 81.78. Held-out is higher for several (b 81.67 without d3-mini, 81.74 with; a' 81.63)
  against 81.59, so val and held-out disagree by ~0.5; val (559 items, no code) is the noisier of the two. Recorded as
  a lead to recheck once code items are in (more train data; held-out has code, val does not).
Run note: spend reached ~$2.60 (> $2.50 cap) with gemini at 520/594 (code answers average ~2,000 output tokens; in-flight requests overshot its $1.50 stop). Stopped; remaining 74 gemini items (~$0.29) need approval. pplx features rerun on the :free id.
Approved (2026-12-12): finish the 74 gemini code items, ~$0.29 (total ~$2.90).
Run note: the 74 cost $0.59 actual (longest answers; in-flight overshoot of the $0.40 stop). Experiment total ~$3.20. All 594 x 4 labelled.

Result (2026-12-12), code items in step 2 (2): code labels on all 594 x 4 arms ($3.20 actual, over the $2.50 cap as
logged); d3-mini retrained with code (runs/router-s1h2c-mini, best val loss 0.399 at step 600, val now includes 53
code items). Data data/router_s1h2c_4arms.jsonl: 6,181 rows (train 4,741, val 612, held-out 827; code 446/53/95).
"Before" = ridges without code rows + 1.2's d3-mini (its predictions added for the code items), same val/held-out.
(runs/code_before.txt, runs/code_after.txt; train-fitted rows)
  1.2 settings (t 0.60, lam 50.1, d3-mini always): held-out 79.68 -> 80.37 (+0.69). On held-out code items cost
      $6.52 -> $1.22/1K, acc 0.842 -> 0.800 (code S 73.30 -> 75.33); non-code 81.18 -> 81.06.
  Close-call (emb cheap): best val 79.99 -> 80.41; held-out 79.90 -> 80.12.
  Best on val overall: before (A) emb + pplx 80.20 (held-out 81.12); after (A) emb 80.41 (held-out 80.12). Val and
  held-out disagree by ~1 point between these two, larger than every difference being chosen.
  Trees (gbdt alone, after): val 79.23, held-out 81.19 (code S 78.33): again the best held-out, the worst val.
RouterArena check of the size of the code effect (our 1.2 predictions, diagnostic only, no choice made from it):
  385 LiveCodeBench queries (4.6%) carry 16% of 1.2's cost ($0.097/1K); 236 went to gemini, 146 gemma; acc 0.917.
  Cutting code cost by ~80% at -4 pt code accuracy would be about -$0.075/1K and -0.2 pt overall: about +0.05-0.1 S.
Conclusion: selection on val cannot separate the candidates; the next step is a lower-noise selection (cross-validated
over train + val), not another candidate.

## 2026-12-12: selection by cross-validation over train + val (declared before running; $0, user approved)

Why: val (612 items) and held-out disagree by up to ~1 S point between candidates, more than the differences being
chosen. Method: the 5,353 train + val rows of data/router_s1h2c_4arms.jsonl (code included), 5-fold GroupKFold by
passage group. In each fold every candidate is fitted on 4 folds and predicts the 5th, giving out-of-fold P(correct)
and cost for every row; t and lam are chosen per candidate on the pooled out-of-fold S; a paired bootstrap over rows
(2,000 draws, groups resampled) gives each candidate's S difference against the emb-ridge router with its interval.
Candidates (d3-mini cannot be refitted per fold, so all are d3-mini-free): emb ridge; emb + pplx ridge; trees alone;
trees P with ridge cost; mean(trees, emb ridge) with ridge cost. Trees use inner out-of-fold ridge predictions as in
eval/gbdt_router.py. Router cost: embedding (+ pplx call for those using it), step 1 as in 1.2. Held-out is then
reported for each at its CV-chosen t, lam, fitted on all of train + val. A candidate is preferred only if its
bootstrap interval against the emb ridge excludes 0; the d3-mini routers are compared on held-out only.

Result (2026-12-12), CV selection (runs/cv_select.txt): no candidate separates from the emb-ridge router.
  CV S (pooled out-of-fold, train + val incl. code), diff vs emb ridge [95% group-bootstrap interval], held-out:
    emb ridge 77.88 (t 0.60, lam 79.4) | held-out 79.87
    emb + pplx ridge 77.95 (t 0.65, lam 70.8) +0.07 [-0.27, +0.39] | held-out 80.60
    trees 77.45 -0.43 [-0.89, +0.01] | held-out 80.19
    trees P, ridge cost 77.37 -0.51 [-1.14, +0.06] | held-out 79.12
    mean(trees, emb ridge) 77.95 +0.06 [-0.29, +0.39] | held-out 80.54
  The trees' held-out lead was noise (CV ranks them last). Even with 5,353 rows the interval half-width is ~0.35 S,
  about the size of the gap to #1 (0.50); every step-2 change tried since 1.1 is inside it.

## 2026-12-12: 1.3 candidate RouterArena checkpoint (declared; user approved, cap $2)

Single candidate fixed before the run by a rule stated in advance (tied best in CV, cheapest router): step 1 as 1.2
(jev~~d1.3, lettered + detected label items); step 2 P(correct) and cost from ridges on [embedding, 3 x pplx-decider
probabilities], fitted on train + val of data/router_s1h2c_4arms.jsonl (code included), no d3-mini; t 0.65, lam 70.8
(CV-chosen). Router cost: embedding + pplx call (priced at RouterArena's $0.02/M input). Decision rule set now: if
full S > 78.30 it is the 1.3 submission; otherwise 1.2 stays and nothing else is tried on RouterArena for this table.
Run note (1.3 checkpoint): fill_answers for newly routed queries, --max-usd 1.6 (in-flight overshoot seen earlier; leaves room under the $2 cap).
Run note: llm_inference/run.py answered 795 queries itself (our data/ra_cache rows had not been copied into cached_results; ~$0.21 list, mostly v4-flash). Replaced cached_results for the 4 arms + jev with data/ra_cache (RouterArena-made rows backed up in runs/ra_v13_cached_backup); inference re-run with no API key.

Result (2026-12-12), 1.3 candidate on RouterArena full: accuracy 0.7969, $0.3525/1K, **S 77.25**, 0 abnormal.
1.2 was 0.8140 at $0.617/1K, S 77.80. Cost fell 43% (step 2 to gemini 1,746 vs 2,906) but accuracy fell 1.7 pt,
more than the cost gain is worth. By the rule declared before the run, 1.3 is not submitted, 1.2 stays, and nothing
more is tried on RouterArena for this price table. Spend ~$0.40 ($0.16 our answers + ~$0.21 RouterArena's own
inference before the cache fix). Files: runs/ra_v13/; the worktree is restored to 1.2's predictions, class and
decisions (runs/ra_v12_backup). On our held-out the same router was +0.4 over 1.2 (80.60 vs ~80.2), so local gains of
this size do not carry over; RouterArena's step-2 mix punishes cheaper arms more than ours does.

Result (logged 2026-12-12; run 2026-12-11), 1.2 phase A on RouterArena (2026-12-08 table, local evaluator, re-scored
offline 2026-12-12 with identical output): full accuracy 0.8140, $0.6170/1K (answers $4.364092, router calls
$0.818379), **S 77.80**, 0 abnormal; robustness 0.7929 (1.1: 77.69 / 81.39 / $0.6493 / 0.8119). Label detector fired
on 141 of 8,400 queries. Decision (2026-12-12, user): submit 1.2 as an update to the Prakani entry.

## 2026-12-14: arms used by the top two routers, re-screen (declared before calls; user approved, cap $5)

After the re-priced leaderboard (#305), the user asked which models the top two routers use (DT-Router,
Liner Router v2; read from their public configs). Their configs only suggested candidates; every decision is made
on our own items, as before. Only models listed in RouterArena's current price table are considered:
gemini-3-flash-preview is excluded (price dated 2026-09-27, not refreshed by the 12-08 sync; retired for us since
2026-11-23). Already screened, negative, not re-run: ling-3.0-flash (staged check 2026-12-11: val 81.02 / held-out
80.29 vs 81.62 / 81.19), deepseek-v4-flash@high (smoke 2026-12-11: oracle +0.20 < 0.5), gemini-3.8-flash@low
(2026-12-03: identical to minimal on 30 hard items). Not yet checked in the current router: z-ai/glm-5.3-flash
(always reasons; relace/fp4; labelled 2026-11-23 on 1,021 of the 1,291 val + held-out items). Run: glm on the 270
missing hard items (`runs/glm_hard_ids.txt`, items_all.jsonl), est. ~$0.5-1 actual, cap $2; then the staged check
as for gemma@think and ling (`eval/extra_arm.py z-ai/glm-5.3-flash`, 2026-12-08 prices, step 1 = R1, t and lam on
val). Rule: keep glm if held-out S rises by >= 0.3 with val agreeing; otherwise stop, and the pool stays.

Result (`runs/extra_arm_glm.txt`; glm on 270 hard items, 270 ok, spend $0.32 actual):

| router (step 1 = R1) | val S | held-out acc | $/1K | held-out S | glm routed |
|---|---|---|---|---|---|
| **1.2, 4 arms** | **81.62** | 0.8648 | 0.904 | **81.19** | |
| + glm-5.3-flash | 80.17 | 0.8727 | 2.069 | 79.69 | 40% |
| ridge only, 4 arms | 81.05 | 0.8499 | 0.673 | 80.59 | |
| ridge only, + glm | 80.99 | 0.8495 | 0.906 | 79.95 | 36% |

glm adds 0.8 pt accuracy at 2.3x the cost (it always reasons; hard items $7.05/1K); val and held-out both fall.
Rule not met: glm is not added. With ling, v4-flash@high and gemini@low already negative, none of the listed arms the
top two routers use improves our pool on our items; the pool stays.
