"""Staged check of extra arms on top of the 1.2 candidate (docs/experiments.md 2026-12-11). No API calls.

1.2 candidate: step 1 = jev~~d1.3-ultra on lettered options and on label items (t chosen on val), the 1.1 router
(emb + d3-mini) over the 4 arms, prices RouterArena 2026-12-08. An extra arm is labelled on val + held-out only; its
P(correct) and cost come from embedding ridges fitted on val (out-of-fold GroupKFold 5 for val items, all of val for
held-out items). t and lam chosen on val, held-out reported.

    python eval/extra_arm.py google/gemma-4-31b-it@think [inclusionai/ling-3.0-flash ...]
"""
import contextlib
import io
import json
import sys

ARMS = sys.argv[1:]
sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from baseline import fit_predict, route  # noqa: E402
from frontier import arena_s  # noqa: E402
from pool import cache_path  # noqa: E402

d = r.d
d.C, d.cost_hat = r.C_new, r.H_new
task = np.array([d.items[i]["task"] for i in d.ids])
d.mcq = np.isin(task, ["mcq", "label"])  # R1 (the detector finds every val/held-out label item in our template)
src = d.step1("jev-1.14~~d1.3-ultra")
groups = np.array([json.loads(l)["group"] for l in open(d.a.data)])
ev = d.va | d.te


def arm_cols(arm):
    rows = {x["id"]: x for x in map(json.loads, open(cache_path(arm))) if x.get("ok")}
    p = r.prices.get(arm) or r.prices[arm.split("@")[0]]
    s = np.array([rows[i]["score"] if i in rows else np.nan for i in d.ids])
    c = np.array([(rows[i]["input_tokens"] * p["input_token_price_per_million"]
                   + rows[i]["output_tokens"] * p["output_token_price_per_million"]) / 1e6 if i in rows else np.nan
                  for i in d.ids])
    have = ~np.isnan(s)
    ps, pc = np.full(len(d.ids), np.nan), np.full(len(d.ids), np.nan)
    v = np.where(d.va & have)[0]
    for tr, te in GroupKFold(5).split(v, groups=groups[v]):
        a, b = fit_predict(d.X[v[tr]], s[v[tr], None], c[v[tr], None], d.X[v[te]])
        ps[v[te]], pc[v[te]] = a[:, 0], b[:, 0]
    h = np.where(d.te & have)[0]
    a, b = fit_predict(d.X[v], s[v, None], c[v, None], d.X[h])
    ps[h], pc[h] = a[:, 0], b[:, 0]
    return s, c, ps, pc, have


cols = {a: arm_cols(a) for a in ARMS}
keep = ev & np.all([cols[a][4] for a in ARMS], axis=0)
print(f"items labelled by every extra arm: val {int((keep & d.va).sum())} / {int(d.va.sum())}, "
      f"held-out {int((keep & d.te).sum())} / {int(d.te.sum())}")
P4, H4, S4, C4 = d.P, d.cost_hat, d.S, d.C
names = [x.split("/")[-1] for x in d.arms]


def run(label, extra, base_p=None):
    sel = [cols[a] for a in extra]
    P = np.c_[(P4 if base_p is None else base_p), *[x[2] for x in sel]] if sel else (P4 if base_p is None else base_p)
    d.P = P
    d.cost_hat = np.c_[H4, *[x[3] for x in sel]] if sel else H4
    d.S = np.c_[S4, *[x[0] for x in sel]] if sel else S4
    d.C = np.c_[C4, *[x[1] for x in sel]] if sel else C4
    s, t, l = max(((arena_s(*d.outcome(d.va & keep, t, l, src)[:2]), t, l) for t in d.THRS if t is not None
                   for l in d.LAMS), key=lambda x: x[0])
    acc, cost, take = d.outcome(d.te & keep, t, l, src)
    ah, ch, _ = d.outcome(d.te & keep & d.hard, t, l, src)
    m = d.te & keep
    has, conf, _, _ = src
    routed = ~(has[m] & (conf[m] >= t))
    pick = route(d.P[m], d.cost_hat[m], l)[routed]
    share = " ".join(f"{n[:10]} {(pick == k).mean():.0%}" for k, n in enumerate(names + [a.split('/')[-1] for a in extra]))
    print(f"  {label:34s} val S {s:6.2f} (t {t}, lam {l:5.1f}) | held-out acc {acc:.4f} ${cost:.3f}/1K "
          f"S {arena_s(acc, cost):6.2f} | hard {ah:.3f} ${ch:.3f} | routed: {share}")


print("emb + d3-mini for the 4 arms (the released mix); extra arms by val-fitted ridges:")
run("1.2 candidate (4 arms)", [])
for a in ARMS:
    run(f"+ {a.split('/')[-1]}", [a])
if len(ARMS) > 1:
    run("+ " + " + ".join(a.split("/")[-1][:12] for a in ARMS), ARMS)
print("ridge only for every arm (like for like):")
run("4 arms", [], d.base_s)
for a in ARMS:
    run(f"+ {a.split('/')[-1]}", [a], d.base_s)
