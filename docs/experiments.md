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
