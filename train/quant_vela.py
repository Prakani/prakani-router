"""Export and quantise the fine-tuned vela pico lite router (train_vela.py's best.pt) for CPU, and package it.

One ONNX graph: token ids -> P(correct) per arm and predicted cost per arm (USD per query); encoder, mean pool and
both heads inside, so a user needs only onnxruntime + tokenizers. The fp32 graph is the exact reference (as the
vllm-sr exports keep it); int8 variants are measured against it, never against another quantised file:

  dynamic: activations quantised per call. U8S8 (signed int8 weights) per tensor, and per channel with 7-bit weights
           (reduce_range, ONNX Runtime's fix for VPMADDUBSW saturation on AVX2 / AVX-512 without VNNI); U8U8
           (unsigned weights: no saturation on any x86, ONNX Runtime's first choice on AVX2), per tensor and channel.
  static:  activation ranges fixed from --n-calib TRAIN queries (QDQ), weights per channel.
Every variant keeps the heads in fp32 and the MLP down projections in fp32 (as the vela package's own int8 encoder);
matmuls between two activations (attention scores) are left in fp32 by the quantiser.

  weight-only: weights in 8 or 4 bits per block (MatMulNBits), activations not quantised.

The int8 file shipped is the fastest variant that makes fp32's choice on >= 99.5% of VAL queries where fp32's choice is
clear (best arm ahead of the runner-up by > 0.02 in P - lam * cost, lam = fp32's val-chosen one); near-ties may flip.
Held-out is reported, not used. Measured on this machine's CPU only; int8 kernels differ between CPUs.

    python train/quant_vela.py --run runs/router-vela-pico-aug-fz12 --out hf/prakani-lite-router-0.1
"""
import argparse
import json
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn

from baseline import query_text, route
from frontier import arena_s
from train_vela import Router

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="/models/vela3.1-pico-150m")
ap.add_argument("--data", default="data/router_s1h2_4arms.jsonl")
ap.add_argument("--items", default="data/items_all.jsonl")
ap.add_argument("--max-len", type=int, default=1024)
ap.add_argument("--n-calib", type=int, default=300)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--only", nargs="*", help="evaluate only these variants (names as in VARIANTS)")
ap.add_argument("--sens-base", help="a VARIANTS name: find the layers it hurts most (one layer quantised at a time, "
                "on --sens-n val queries), then evaluate it with the worst 2/4/6/8 layers kept in fp32")
ap.add_argument("--sens-n", type=int, default=300)
a = ap.parse_args()
sys.path.insert(0, a.base)
from vela3_encoder import DecisionEncoder  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,  # noqa: E402
                                      quantize_dynamic, quantize_static)
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

out, work = Path(a.out), Path(a.run) / "onnx"
out.mkdir(parents=True, exist_ok=True)
work.mkdir(parents=True, exist_ok=True)
arms = json.load(open(f"{a.run}/train-summary.json"))["arms"]
log = open(work / "quant_report.txt", "w")


def say(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


# ---- fp32 export ----
fp32 = work / "router_fp32.onnx"
de = DecisionEncoder.load(a.base, device="cpu")
tok = de.tok
if not fp32.exists():
    model = Router(de.encoder, len(arms))
    model.load_state_dict(torch.load(f"{a.run}/best.pt", map_location="cpu"))
    model.eval()

    class Export(nn.Module):
        def __init__(self, r):
            super().__init__()
            self.r = r

        def forward(self, input_ids, attention_mask):
            zs, zc = self.r(input_ids, attention_mask)
            return torch.sigmoid(zs), torch.exp(zc)

    ex = tok(["What is the capital of France?", "A longer example query used only to trace the graph for export."],
             padding=True, return_tensors="pt")
    torch.onnx.export(Export(model), (ex["input_ids"], ex["attention_mask"]), str(fp32), dynamo=False,
                      opset_version=18, input_names=["input_ids", "attention_mask"],
                      output_names=["p_correct", "cost_usd"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "p_correct": {0: "batch"}, "cost_usd": {0: "batch"}})
g = onnx.load(str(fp32), load_external_data=False)
down = [n.name for n in g.graph.node if n.op_type == "MatMul" and "down_proj" in n.name]
heads = [n.name for n in g.graph.node if n.op_type in ("MatMul", "Gemm") and "/encoder/" not in n.name]
rope = [n.name for n in g.graph.node if n.op_type == "MatMul" and "/encoder/layers." not in n.name and "/encoder/" in n.name]
keep = down + heads + rope  # RoPE frequency products stay exact (as the vllm-sr exports keep their buffers)
quantisable = [n.name for n in g.graph.node if n.op_type == "MatMul" and n.name not in keep and "_proj/" in n.name]

# ---- data: tokenised with the plain tokenizers library (what the package uses) ----
fast = Tokenizer.from_file(str(Path(a.base) / "tokenizer.json"))
fast.enable_truncation(a.max_len)
rows = [json.loads(l) for l in open(a.data)]
items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
ev = [r for r in rows if r["part"] in ("val", "heldout")]
ids = [e.ids for e in fast.encode_batch([query_text(items[r["id"]]) for r in ev])]
train = [r for r in rows if r["part"] == "train"]
random.Random(0).shuffle(train)
calib = [e.ids for e in fast.encode_batch([query_text(items[r["id"]]) for r in train[:a.n_calib]])]
S = np.array([[r["scores"][x] for x in arms] for r in ev])
C = np.array([[r["costs"][x] for x in arms] for r in ev])
part = np.array([r["part"] for r in ev])
va, te = part == "val", part == "heldout"
LAMS = np.concatenate([[0.0], np.logspace(0, 3, 61)])


def outcome(P, H, m, lam):
    k = route(P[m], H[m], lam)
    j = np.arange(m.sum())
    return S[m][j, k].mean(), C[m][j, k].mean() * 1000, k


def val_lam(P, H):
    return max(LAMS, key=lambda l: arena_s(*outcome(P, H, va, l)[:2]))


def predict(path, sub=None):
    sub = range(len(ids)) if sub is None else sub
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = a.threads, 1
    s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    P, H, lat = np.zeros((len(ids), len(arms))), np.zeros((len(ids), len(arms))), []
    x = np.array([ids[0]], dtype=np.int64)
    for _ in range(2):
        s.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})
    for k in sub:
        x = np.array([ids[k]], dtype=np.int64)
        t0 = time.perf_counter()
        p, c = s.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})
        lat.append((time.perf_counter() - t0) * 1000)
        P[k], H[k] = p[0], c[0]
    return P, H, np.array(lat)


class Calib(CalibrationDataReader):
    def __init__(self):
        self.it = iter(calib)

    def get_next(self):
        t = next(self.it, None)
        if t is None:
            return None
        x = np.array([t], dtype=np.int64)
        return {"input_ids": x, "attention_mask": np.ones_like(x)}


def dyn(wt, pc, rr, extra_keep=(), only=None):
    if only is not None:  # quantise just these nodes
        return lambda dst: quantize_dynamic(str(fp32), str(dst), weight_type=wt, per_channel=pc, reduce_range=rr,
                                            nodes_to_quantize=list(only))
    return lambda dst: quantize_dynamic(str(fp32), str(dst), weight_type=wt, per_channel=pc, reduce_range=rr,
                                        nodes_to_exclude=keep + list(extra_keep))


def stat(wt, pc, rr, method):
    return lambda dst: quantize_static(
        str(fp32), str(dst), Calib(), quant_format=QuantFormat.QDQ, op_types_to_quantize=["MatMul"],
        activation_type=QuantType.QUInt8, weight_type=wt, per_channel=pc, reduce_range=rr,
        calibrate_method=method, nodes_to_exclude=keep,
        extra_options={"CalibMovingAverage": method == CalibrationMethod.MinMax})


def wo(bits, block, acc):
    """Weight-only: weights stored in `bits` per block of `block` input rows (MatMulNBits), activations stay fp32
    (accuracy_level 1: fp32 compute) or are quantised per block inside the kernel (4: int8 compute). No activation
    outliers to clip, so the down projections are quantised too; heads and RoPE stay fp32."""
    def make(dst):
        q = MatMulNBitsQuantizer(onnx.load(str(fp32)), bits=bits, block_size=block, is_symmetric=True,
                                 accuracy_level=acc, nodes_to_exclude=heads + rope, op_types_to_quantize=("MatMul",))
        q.process()
        m = q.model
        m.save_model_to_file(str(dst), use_external_data_format=False) if hasattr(m, "save_model_to_file") \
            else onnx.save(m, str(dst))
    return make


VARIANTS = {
    "weight-only int8 block 32, fp32 compute": wo(8, 32, 1),
    "weight-only int8 block 128, fp32 compute": wo(8, 128, 1),
    "weight-only int8 block 32, int8 compute": wo(8, 32, 4),
    "weight-only int4 block 32, fp32 compute": wo(4, 32, 1),
    "dyn U8S8 per-tensor": dyn(QuantType.QInt8, False, False),
    "dyn U8S8 per-channel 7-bit": dyn(QuantType.QInt8, True, True),
    "dyn U8U8 per-tensor": dyn(QuantType.QUInt8, False, False),
    "dyn U8U8 per-channel": dyn(QuantType.QUInt8, True, False),
    "static U8S8 per-channel 7-bit minmax": stat(QuantType.QInt8, True, True, CalibrationMethod.MinMax),
    "static U8U8 per-channel minmax": stat(QuantType.QUInt8, True, False, CalibrationMethod.MinMax),
    # (percentile calibration, which holds a histogram of every activation, ran out of memory here; minmax lost to
    # every dynamic variant, see runs/quant_sweep1.txt)
}

say(f"CPU: {next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))}; "
    f"flags: {sorted(f for f in ('avx2', 'avx512f', 'avx512_vnni', 'avx_vnni', 'amx_int8') if f in open('/proc/cpuinfo').read().split())}; "
    f"onnxruntime {ort.__version__}; threads {a.threads}; {len(ids)} val+held-out queries, {len(calib)} train queries for calibration")
say(f"kept fp32: {len(down)} down_proj MatMuls + heads {heads}")

P0, H0, lat0 = predict(fp32)
lam0 = val_lam(P0, H0)
_, _, k0v = outcome(P0, H0, va, lam0)
_, _, k0t = outcome(P0, H0, te, lam0)
U0 = P0 - lam0 * H0
U0s = np.sort(U0, axis=1)
margin = U0s[:, -1] - U0s[:, -2]
margin_v, clear_t = margin[va], margin[te] > 0.02
say(f"fp32 choices with a margin > 0.02: val {np.mean(margin_v > 0.02):.3f}, held-out {np.mean(clear_t):.3f}")
res = {"fp32": dict(P=P0, H=H0, lat=lat0, size=fp32.stat().st_size, val_same=1.0, val_clear=1.0, path=fp32)}


def report(name):
    r = res[name]
    P, H = r["P"], r["H"]
    dp = np.abs(P - P0)
    dc = np.abs(np.log(H / H0))
    _, _, kv = outcome(P, H, va, lam0)
    _, _, kt = outcome(P, H, te, lam0)
    r["val_same"] = float(np.mean(kv == k0v))
    clear = margin_v > 0.02  # fp32's best arm beats its runner-up by > 0.02 in P - lam * cost
    r["val_clear"] = float(np.mean(kv[clear] == k0v[clear]))
    lam = val_lam(P, H)
    acc, cost, _ = outcome(P, H, te, lam)
    say(f"{name:42s} {r['size'] / 1e6:4.0f} MB | same pick as fp32 at lam {lam0:.1f}: val {r['val_same']:.3f} "
        f"held-out {np.mean(kt == k0t):.3f} (clear choices: val {np.mean(kv[clear] == k0v[clear]):.3f}, "
        f"held-out {np.mean(kt[clear_t] == k0t[clear_t]):.3f}) | |dp| median {np.median(dp):.4f} p99 {np.percentile(dp, 99):.4f} "
        f"max {dp.max():.4f} | cost x p99 {np.exp(np.percentile(dc, 99)):.2f} max {np.exp(dc.max()):.2f} | "
        f"held-out (own val lam {lam:.1f}) acc {acc:.3f} ${cost:.2f} S {arena_s(acc, cost):.2f} | "
        f"latency median {np.median(r['lat']):.0f} ms p90 {np.percentile(r['lat'], 90):.0f} ms")


report("fp32")
for i, (name, make) in enumerate(VARIANTS.items()):
    if a.only and name not in a.only:
        continue
    dst = work / f"q{i}.onnx"
    try:
        t0 = time.time()
        make(dst)
        P, H, lat = predict(dst)
        res[name] = dict(P=P, H=H, lat=lat, size=dst.stat().st_size, path=dst)
        report(name)
        say(f"{'':42s} (quantise + evaluate {time.time() - t0:.0f} s)")
    except Exception as e:  # a variant this onnxruntime can't build or run is reported, not fatal
        say(f"{name:42s} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
        traceback.print_exc()

# ---- mixed precision: which layers does int8 hurt most? ----
DYN_ARGS = {"dyn U8S8 per-channel 7-bit": (QuantType.QInt8, True, True), "dyn U8U8 per-tensor": (QuantType.QUInt8, False, False),
            "dyn U8U8 per-channel": (QuantType.QUInt8, True, False), "dyn U8S8 per-tensor": (QuantType.QInt8, False, False)}
if a.sens_base:
    wt, pc, rr = DYN_ARGS[a.sens_base]
    vi = np.where(va)[0]
    sub = sorted(random.Random(1).sample(list(vi), min(a.sens_n, len(vi))))
    sens = {}
    groups = {f"layer {L}": [n for n in quantisable if f"/layers.{L}/" in n] for L in range(24)}
    groups.update({f"all {t}": [n for n in quantisable if f"/{t}/" in n]
                   for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")})
    for gname, nodes in groups.items():
        dst = work / "sens.onnx"
        dyn(wt, pc, rr, only=nodes)(dst)
        P, H, _ = predict(dst, sub)
        dp = np.abs(P[sub] - P0[sub]).mean()
        dc = np.abs(np.log(H[sub] / H0[sub])).mean()
        sens[gname] = dp + dc  # error this group alone adds (P and log cost, mean over the val subset)
        say(f"sensitivity {gname:16s} ({len(nodes):3d} MatMuls int8 alone): mean |dp| {dp:.5f}, mean |dlog cost| {dc:.5f}")
    layer_rank = sorted((g for g in sens if g.startswith("layer")), key=lambda g: -sens[g])
    say("layers by sensitivity: " + ", ".join(f"{g.split()[1]} ({sens[g]:.4f})" for g in layer_rank))
    for kk in (2, 4, 6, 8):
        worst = [int(g.split()[1]) for g in layer_rank[:kk]]
        extra = [n for n in quantisable if any(f"/layers.{L}/" in n for L in worst)]
        name = f"{a.sens_base}, fp32 layers {sorted(worst)}"
        dst = work / f"mixed{kk}.onnx"
        dyn(wt, pc, rr, extra_keep=extra)(dst)
        P, H, lat = predict(dst)
        res[name] = dict(P=P, H=H, lat=lat, size=dst.stat().st_size, path=dst)
        report(name)
    json.dump(sens, open(work / "sensitivity.json", "w"), indent=1)

# ---- package: fp32 reference + the fastest int8 variant that keeps fp32's clear choices on val ----
# (near-ties, where two arms are within 0.02, may flip either way at no cost in accuracy or spend)
ok = [n for n in res if n != "fp32" and res[n]["val_clear"] >= 0.995]
best = min(ok, key=lambda n: np.median(res[n]["lat"]))
say(f"int8 shipped: {best} (val agreement with fp32: all choices {res[best]['val_same']:.3f}, clear choices "
    f"{res[best]['val_clear']:.3f}; median {np.median(res[best]['lat']):.0f} ms against fp32's {np.median(lat0):.0f} ms)")
shutil.copy(fp32, out / "router_fp32.onnx")
shutil.copy(res[best]["path"], out / "router_int8.onnx")
for f in ("tokenizer.json", "tokenizer_config.json", "LICENSE"):
    shutil.copy(Path(a.base) / f, out / f)
presets = {}
for prec, name in (("fp32", "fp32"), ("int8", best)):
    P, H = res[name]["P"], res[name]["H"]
    presets[prec] = {}
    for pname, lam in (("quality", 10.0), ("balanced", lam0), ("cheap", 200.0)):
        acc, cost, k = outcome(P, H, te, lam)
        presets[prec][pname] = {"lam": float(round(lam, 2)), "heldout_accuracy": round(float(acc), 3),
                                "heldout_usd_per_1k": round(float(cost), 3),
                                "heldout_arm_share": {x: round(float(np.mean(k == i)), 3) for i, x in enumerate(arms)}}
        say(f"preset {prec} {pname:8s} lam {lam:6.1f}: held-out acc {acc:.3f} ${cost:.2f}/1K")
json.dump({"int8_variant": best, "presets": presets,
           "agreement": {n: {"val_all": res[n]["val_same"], "val_clear": res[n]["val_clear"]} for n in res}},
          open(work / "quant_choice.json", "w"), indent=1)

# router.json: arms, the OpenRouter call each was trained on (callers/pool.py), files and presets
from pool import POOL  # noqa: E402
orr = {}
for x in arms:
    prov = POOL[x]["provider"] if isinstance(POOL[x]["provider"], list) else [POOL[x]["provider"]]
    orr[x] = {"model": POOL[x]["model"], "extra": POOL[x]["extra"],
              "provider": {"order": prov, "only": prov, "allow_fallbacks": True} if len(prov) > 1
              else {"only": prov, "allow_fallbacks": False}}
json.dump({"name": "Prakani Lite Router 0.1", "arms": arms, "base_model": "vllm-sr/vela3.1-pico-150m",
           "onnx": {"fp32": "router_fp32.onnx", "int8": "router_int8.onnx"},
           "int8": f"{best}; MLP down projections, heads and RoPE frequencies in fp32",
           "onnx_inputs": ["input_ids", "attention_mask"],
           "onnx_outputs": {"p_correct": "P(correct) per arm", "cost_usd": "predicted USD per query, per arm"},
           "tokenizer": "tokenizer.json", "max_tokens": a.max_len, "pooling": "mean over tokens",
           "pick": "argmax over arms of p_correct - lam * cost_usd", "presets": presets, "openrouter": orr},
          open(out / "router.json", "w"), indent=1)
say(f"wrote {out}")
