"""Toward #1: non-linear step-2 scorer on pplx features + emb-ridge predictions (docs/experiments.md 2026-12-12).

Per arm, HistGradientBoosting for P(correct) and log cost on: out-of-fold emb-ridge predictions (score and log cost
per arm; 5-fold on train, train-fitted for val/held-out), the 18 pplx-decider probabilities and log prompt length.
Used (a) alone, (b) averaged with the emb ridge, (c) as the cheap scorer in the close-call d3-mini rule. t, lam and
margin chosen on val; held-out reported. No API calls.
"""
import sys

sys.argv = [sys.argv[0]]
import d3_gate as g  # noqa: E402  (prints the close-call results first)
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from baseline import fit_predict  # noqa: E402

d, C = g.d, g.C
A = len(d.arms)
logC = np.log(C + 1e-9)

# out-of-fold emb-ridge predictions on train; train-fitted elsewhere
oof_s, oof_c = g.emb_s.copy(), np.log(g.H).copy()
tri = np.flatnonzero(d.tr)
for a, b in KFold(5, shuffle=True, random_state=0).split(tri):
    fa, fb = tri[a], tri[b]
    s, c = fit_predict(d.X[fa], d.S[fa], C[fa], d.X[fb])
    oof_s[fb], oof_c[fb] = s, np.log(c)
plen = np.log1p([len(d.items[i]["prompt"]) if "prompt" in d.items[i] else len(d.items[i].get("question", ""))
                 for i in d.ids])
Z = np.c_[oof_s, oof_c, g.F, plen]
print(f"\nmeta features: {Z.shape[1]}")


def gbdt(y, seed):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
                                      l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                      random_state=seed)
    return m.fit(Z[d.tr], y[d.tr]).predict(Z)


Ps = np.clip(np.stack([np.mean([gbdt(d.S[:, k], s) for s in range(3)], 0) for k in range(A)], 1), 0, 1)
Hs = np.exp(np.stack([np.mean([gbdt(logC[:, k], s) for s in range(3)], 0) for k in range(A)], 1))
ev = d.va | d.te
print("held-out score MSE: emb ridge {:.4f}, gbdt {:.4f}, 1.2 P {:.4f}".format(
    *[((P[d.te] - d.S[d.te]) ** 2).mean() for P in (g.emb_s, Ps, g.full)]))
print("held-out log-cost corr (gemini): ridge {:.3f}, gbdt {:.3f}".format(
    *[np.corrcoef(np.log(H[d.te, 3]), logC[d.te, 3])[0, 1] for H in (g.H, Hs)]))
rc_cheap = g.emb_usd + g.pplx_usd
no_d3 = [0.0]
print("non-linear scorer (fitted on train)")
for label, cheap, H in [("(a) gbdt alone", Ps, Hs), ("(a') gbdt P, ridge cost", Ps, g.H),
                        ("(b) mean(gbdt, emb ridge)", (Ps + g.emb_s) / 2, g.H)]:
    g.MARGINS, saved = no_d3, g.MARGINS
    g.run(label + ", never d3-mini", cheap, g.full, H, rc_cheap)
    g.MARGINS = saved
    g.run("(c) " + label + ", d3-mini on close calls", cheap, (cheap + g.d3) / 2, H, rc_cheap)
