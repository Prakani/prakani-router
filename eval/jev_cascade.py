"""jev cascade on multiple-choice / label items: answer with jev; when its top probability is below a threshold
(chosen on train items), also call a stronger arm and use its answer. jev is always paid."""

import json

import numpy as np

from frontier import arena_s
from pool_report import load

items = {json.loads(l)["id"]: json.loads(l) for l in open("data/items.jsonl")}
jev = {r["id"]: r for r in map(json.loads, open("data/pool/typesafe__jev-1.14__decisions.jsonl")) if r.get("ok")}


# every fallback is compared on the same items: all jev items, thresholds <= MAX_THR. inkling-2-mini was run only
# on items with jev confidence < 0.90, so MAX_THR is 0.90 (an escalated item then always has a fallback answer).
MAX_THR = 0.90


def arr(sel, st):
    conf = np.array([max(jev[i]["probabilities"].values()) for i in sel])
    js = np.array([jev[i]["score"] for i in sel])
    jc = np.array([jev[i]["routerarena_usd"] for i in sel])
    ss = np.array([st[i]["score"] if i in st else np.nan for i in sel])
    sc = np.array([st[i]["routerarena_usd"] if i in st else np.nan for i in sel])
    return conf, js, jc, ss, sc


def run(a, thr):
    conf, js, jc, ss, sc = a
    esc = conf < thr
    assert not np.isnan(ss[esc]).any(), "escalated item without a fallback answer"
    return np.where(esc, np.nan_to_num(ss), js).mean(), (jc + np.where(esc, np.nan_to_num(sc), 0)).mean() * 1000, esc.mean()


for strong in ["deepseek/deepseek-v4.1-flash", "z-ai/glm-5.3-flash", "google/gemma-4-31b-it",
               "thinkingmachines/inkling-2-mini"]:
    st = load(strong, set(jev), items)
    ids = sorted(i for i in jev if i in st or max(jev[i]["probabilities"].values()) >= MAX_THR)
    tr = arr([i for i in ids if items[i]["split"] == "train"], st)
    te = arr([i for i in ids if items[i]["split"] == "heldout"], st)
    grid = np.round(np.arange(0.3, MAX_THR + 1e-9, 0.01), 2)
    best = max(grid, key=lambda t: arena_s(*run(tr, t)[:2]))
    acc, cost, e = run(te, best)
    print(f"jev -> {strong.split('/')[-1]:22s} threshold {best:.2f} (chosen on train): held-out acc {acc:.3f} "
          f"${cost:.3f}/1K S {arena_s(acc, cost):.1f}, escalated {e:.0%}  [{len(te[0])} held-out items]")
    m = te[0] < MAX_THR
    print(f"      on held-out items with jev < {MAX_THR}: fallback acc {np.nanmean(te[3][m]):.3f} vs jev {te[1][m].mean():.3f}, "
          f"fallback ${np.nanmean(te[4][m]) * 1000:.3f}/1K")
    for t in (0.6, 0.7, 0.8, 0.9):
        acc, cost, e = run(te, t)
        print(f"      at {t:.2f}: acc {acc:.3f} ${cost:.3f}/1K S {arena_s(acc, cost):.1f} escalated {e:.0%}")
conf = np.array([max(jev[i]["probabilities"].values()) for i in jev])
sc = np.array([jev[i]["score"] for i in jev])
for lo, hi in [(0, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.01)]:
    m = (conf >= lo) & (conf < hi)
    print(f"  jev confidence {lo:.2f}-{min(hi, 1):.2f}: {m.mean():5.1%} of items, accuracy {sc[m].mean():.3f}")
