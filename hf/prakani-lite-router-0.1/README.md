---
license: apache-2.0
base_model: vllm-sr/vela3.1-pico-150m
pipeline_tag: text-classification
tags: [llm-routing, router, onnx]
---

# Prakani Lite Router 0.1

A CPU router for a four-model OpenRouter pool. For each query it predicts each model's chance of answering correctly
and what the call will cost, then picks one model. It makes one encoder pass per query, with no GPU and no API call.

| | |
|---|---|
| Base | `vllm-sr/vela3.1-pico-150m` encoder (153M), upper 12 of 24 layers fine-tuned |
| Files | `router_fp32.onnx` (605 MB, exact) and `router_int8.onnx` (209 MB, faster). Each holds the encoder, the mean pool and two linear heads |
| Runtime | `onnxruntime`, `tokenizers`, `numpy` |
| Pool | `deepseek/deepseek-v4-flash`, `google/gemma-4-31b-it`, `deepseek/deepseek-v4.1-flash`, `google/gemini-3.8-flash` |

## Run

```bash
pip install onnxruntime tokenizers numpy
python infer_int8.py "Which planet has the most moons?"          # int8: faster, smaller
python infer_fp32.py "Which planet has the most moons?"          # fp32: exact reference
python infer_int8.py --preset cheap --file queries.txt            # one query per line ("\n" for line breaks)
echo "What is 17 * 23?" | python infer_int8.py --lam 0            # stdin; lam 0 = likeliest correct model
```

Each script prints one JSON line per query, with:
- `model`: the chosen model;
- `openrouter_request`: the fields to send with the request, namely the model, its provider routing and its reasoning
  settings;
- `p_correct` and `cost_usd`: every model's prediction.

The predictions assume those endpoints and settings. To use it from Python:

```python
from router import LiteRouter
r = LiteRouter("prakani-lite-router-0.1", preset="balanced", precision="int8")   # or precision="fp32", lam=<float>
d = r.route(user_query)          # d["model"], d["provider"], d["extra"], d["p_correct"], d["cost_usd"]
```

Pick rule: `argmax over models of p_correct - lam * cost_usd`. Higher `lam` is cheaper.

## Presets

Measured on our held-out split (732 queries). The routed model's graded answer is counted, and the cost is what those
calls cost.

| Preset | lam | fp32: accuracy, USD per 1K queries | int8: accuracy, USD per 1K queries |
|---|---|---|---|
| quality | 10 | 0.880, 2.80 | 0.882, 2.82 |
| balanced | 70.8 (chosen on val) | 0.836, 0.72 | 0.840, 0.73 |
| cheap | 200 | 0.802, 0.38 | 0.799, 0.39 |

Always sending every query to gemini-3.8-flash gives 0.880 at $3.01 per 1K.

## fp32 or int8

Both files were measured on 1,291 validation and held-out queries, one query at a time. Latency is the median on an
AMD Ryzen 9 5900X (AVX2) with 4 threads, and memory is the model's share of peak RAM.

| | fp32 | int8 |
|---|---|---|
| Latency at 1 / 2 / 4 threads | 175 / 106 / 69 ms | 108 / 61 / 46 ms |
| RAM | ~870 MB | ~355 MB |
| Same choice as fp32, all queries (val / held-out) | 100% | 94.5% / 93.2% |
| Same choice as fp32, clear choices ¹ (val / held-out) | 100% | 100% / 99.7% |
| P(correct) difference from fp32, median / p99 | 0 | 0.005 / 0.046 |

¹ A choice is clear when the best model beats the runner-up by more than 0.02 in `p_correct - lam * cost_usd`. That
covers 47% of queries. The rest are near-ties, where int8 may pick the other model, with no change in accuracy or
spend on held-out.

**How the int8 file is made.** It uses dynamic int8 with per-channel 7-bit weights. Seven-bit weights avoid int8
overflow on CPUs without VNNI, and work correctly on any CPU. The MLP down projections, the heads and the RoPE
frequencies stay in fp32.

This variant was chosen on val from a sweep:

| Variant | Result |
|---|---|
| Per-tensor | 85.7% same choice on held-out |
| U8U8 | Slower |
| Static calibration | 80% same choice |
| fp32 kept in the most sensitive layers | No better |
| Weight-only 8-bit | 98–99.5% same choice, but slower than fp32 on AVX2 |
| Weight-only 4-bit | 84% same choice |

Quantised kernels differ between CPUs, so check int8 against fp32 on your own hardware if exact choices matter.

## Training

- **Data:** 4,296 training queries from public benchmarks (multiple choice, maths, code, open QA). Each query was
  answered by all four models through OpenRouter and graded. A separate 559 queries were used for validation and 732
  for held-out.
- **Targets:** the per-model grade (BCE) and the log cost of each call (MSE).
- **Training setup:** 4 epochs. Each step showed the training queries in a freshly augmented form (options shuffled or
  one wrong option dropped, context cropped, word dropout, generic instruction wrappers). The embeddings and the lower
  12 layers were frozen, which cut the train/held-out loss gap from 0.15 to 0.03.
- **Checkpoint:** the one with the lowest val loss.

## Limits

- It was trained on single-turn, benchmark-style queries. Multi-turn agent prompts and tool calls are out of
  distribution, so check its picks on your own traffic before relying on the presets.
- It knows only these four models, with these endpoints and settings. Changing the pool means retraining.
- Queries are cut to 1,024 tokens.

## Licence

Apache 2.0. The base encoder `vllm-sr/vela3.1-pico-150m` is also Apache 2.0, and its licence is included.
