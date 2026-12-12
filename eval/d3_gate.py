"""Toward #1: call d3-mini only on close calls; final ridge refit on train + val (docs/experiments.md 2026-12-12).

Route first with a cheap P(correct) (emb ridge, or emb + pplx ridge). If the best arm's P - lam*cost beats the
second best by less than m, call d3-mini and route with P = mean(emb ridge, d3-mini) as in 1.2. Router cost counts
d3-mini (and the pplx call) only where used. m, t, lam chosen on val; held-out reported. No API calls.
"""
import contextlib
import io
import json
import os
import sys

sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402

from baseline import fit_predict  # noqa: E402
from frontier import arena_s  # noqa: E402

sys.path.insert(0, "callers")
from decider_features import QUESTIONS  # noqa: E402

d = r.d
task = np.array([d.items[i]["task"] for i in d.ids])
d.mcq = np.isin(task, ["mcq", "label"])
has, conf, js, jc = d.step1("jev-1.14~~d1.3-ultra")
ev = d.va | d.te
C = r.C_new

rows = {x["id"]: x for x in map(json.loads, open("data/pool/perplexity__pplx-decider-v1.3:free__features.jsonl"))
        if x.get("ok")}
cols = [(q, c) for q, spec in QUESTIONS.items() for c in spec["criteria"]]
F = np.array([[rows[i]["probabilities"][q].get(c, 0.0) for q, c in cols] for i in d.ids])
pplx_usd = np.array([rows[i]["routerarena_usd"] for i in d.ids]) * ev
emb_usd = np.array([d.tok[i]["embeddinggemma-2"] * d.pe_in / 1e6 if e else 0.0 for i, e in zip(d.ids, ev)])
d3_usd = d.rc - emb_usd
d3 = 2 * d.P - d.base_s  # d3-mini's own P(correct)
XF = np.c_[d.X, 3.0 * F]
code = task == "code"
if os.environ.get("NO_CODE_TRAIN"):  # "before": the ridges never see code rows (d3-mini preds come from --preds)
    d.tr = d.tr & ~code
    print(f"NO_CODE_TRAIN: ridges fitted on {d.tr.sum()} train rows without code")


def fits(fit_mask):
    emb_s, H = fit_predict(d.X[fit_mask], d.S[fit_mask], C[fit_mask], d.X)
    pplx_s, _ = fit_predict(XF[fit_mask], d.S[fit_mask], C[fit_mask], XF)
    return emb_s, pplx_s, H


def outcome(m, t, lam, margin, cheap, full, H, cheap_rc):
    """acc, $/1K, share of step-2 items that call d3-mini."""
    i = np.arange(m.sum())
    u1 = cheap[m] - lam * H[m]
    top2 = np.sort(u1, 1)[:, -2:]
    close = (top2[:, 1] - top2[:, 0]) < margin
    pick = np.where(close, np.argmax(full[m] - lam * H[m], 1), np.argmax(u1, 1))
    s, c = d.S[m][i, pick], C[m][i, pick] + cheap_rc[m] + close * d3_usd[m]
    take = has[m] & (conf[m] >= t)
    return (np.where(take, js[m], s).mean(), np.where(take, jc[m], c + jc[m]).mean() * 1000,
            close[~take].mean() if (~take).any() else 0.0)


MARGINS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, np.inf]


def run(label, cheap, full, H, cheap_rc, fixed=None):
    if fixed is None:
        grid = [(t, l, mg) for t in d.THRS if t is not None for l in d.LAMS for mg in MARGINS]
        s, t, l, mg = max(((arena_s(*outcome(d.va, t, l, mg, cheap, full, H, cheap_rc)[:2]), t, l, mg)
                           for t, l, mg in grid), key=lambda x: x[0])
    else:
        t, l, mg = fixed
        s = arena_s(*outcome(d.va, t, l, mg, cheap, full, H, cheap_rc)[:2])
    a, c, share = outcome(d.te, t, l, mg, cheap, full, H, cheap_rc)
    extra = ""
    if (d.te & code).any():
        parts = [(n, outcome(d.te & m_, t, l, mg, cheap, full, H, cheap_rc)) for n, m_ in
                 (("non-code", ~code), ("code", code))]
        extra = " | " + " | ".join(f"{n} {x[0]:.3f} ${x[1]:.2f} S {arena_s(x[0], x[1]):.2f}" for n, x in parts)
    print(f"  {label:46s} val S {s:6.2f} (t {t}, lam {l:5.1f}, m {mg:5}) | held-out acc {a:.4f} ${c:.3f}/1K "
          f"S {arena_s(a, c):6.2f} | d3-mini on {share:.0%} of step 2" + extra)
    return t, l, mg


emb_s, pplx_s, H = fits(d.tr)
full = (emb_s + d3) / 2
assert os.environ.get("NO_CODE_TRAIN") or np.allclose(full[ev], d.P[ev]), "1.2's P not reproduced"
print("fitted on train")
run("1.2 candidate (d3-mini always)", emb_s, full, H, emb_usd, (0.6, 50.1, np.inf))
ka = run("(A) cheap = emb ridge", emb_s, full, H, emb_usd)
kb = run("(A) cheap = emb + pplx ridge", pplx_s, full, H, emb_usd + pplx_usd)
kn = run("    emb + pplx ridge, never d3-mini (B2)", pplx_s, full, H, emb_usd + pplx_usd, None)

print("refitted on train + val, held-out at the settings chosen above")
emb_s2, pplx_s2, H2 = fits(d.tr | d.va)
full2 = (emb_s2 + d3) / 2
run("1.2 candidate (d3-mini always)", emb_s2, full2, H2, emb_usd, (0.6, 50.1, np.inf))
run("(A) cheap = emb ridge", emb_s2, full2, H2, emb_usd, ka)
run("(A) cheap = emb + pplx ridge", pplx_s2, full2, H2, emb_usd + pplx_usd, kb)
