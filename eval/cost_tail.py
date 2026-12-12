"""Toward 79: expected-cost estimates for long-tailed answers, and dropping d3-mini (docs/experiments.md 2026-12-12).

The router scores arms by P(correct) - lam * cost_hat. cost_hat has been exp(ridge on log cost): a typical cost,
not the expected one, so queries likely to make an arm write at length are under-priced. Variants of cost_hat
(all fitted on train), crossed with two P(correct) sources (1.2: emb ridge + d3-mini; B2: emb + pplx ridge, no
d3-mini). t and lam chosen on val, held-out reported. No API calls.
"""
import contextlib
import io
import json
import sys

sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from baseline import ALPHAS, fit_predict, route  # noqa: E402
from frontier import arena_s  # noqa: E402

sys.path.insert(0, "callers")
from decider_features import QUESTIONS  # noqa: E402

d = r.d
d.C, d.cost_hat = r.C_new, r.H_new
task = np.array([d.items[i]["task"] for i in d.ids])
d.mcq = np.isin(task, ["mcq", "label"])
src = d.step1("jev-1.14~~d1.3-ultra")
ev = d.va | d.te

rows = {x["id"]: x for x in map(json.loads, open("data/pool/perplexity__pplx-decider-v1.3:free__features.jsonl"))
        if x.get("ok")}
cols = [(q, c) for q, spec in QUESTIONS.items() for c in spec["criteria"]]
F = np.array([[rows[i]["probabilities"][q].get(c, 0.0) for q, c in cols] for i in d.ids])
pplx_usd = np.array([rows[i]["routerarena_usd"] for i in d.ids])
emb_usd = np.array([d.tok[i]["embeddinggemma-2"] * d.pe_in / 1e6 if e else 0.0 for i, e in zip(d.ids, ev)])
XF = np.c_[d.X, 3.0 * F]
logC = np.log(d.C + 1e-9)
GEM = d.arms.index("google/gemini-3.8-flash")


def ridge(X, y):
    return RidgeCV(alphas=ALPHAS).fit(X[d.tr], y[d.tr]).predict(X)


def log_mu(X):
    return np.stack([ridge(X, logC[:, k]) for k in range(len(d.arms))], 1)


def oof_resid(X):
    """Out-of-fold log-cost residuals on train (zeros elsewhere)."""
    res = np.zeros_like(logC)
    tri = np.flatnonzero(d.tr)
    for a, b in KFold(5, shuffle=True, random_state=0).split(tri):
        fa, fb = tri[a], tri[b]
        for k in range(len(d.arms)):
            m = RidgeCV(alphas=ALPHAS).fit(X[fa], logC[fa, k])
            res[fb, k] = logC[fb, k] - m.predict(X[fb])
    return res


def mean_corrected(X):
    mu, res = log_mu(X), oof_resid(X)
    s2 = np.stack([np.clip(ridge(X, res[:, k] ** 2), 0, None) for k in range(len(d.arms))], 1)
    return np.exp(mu + s2 / 2)


def smeared(X):
    mu, res = log_mu(X), oof_resid(X)
    return np.exp(mu) * np.exp(res[d.tr]).mean(0)


costs = {"(1) log ridge (current)": np.exp(log_mu(d.X)),
         "(2) log ridge + pplx": np.exp(log_mu(XF)),
         "(3) mean-corrected": mean_corrected(d.X),
         "(4) smeared per arm": smeared(d.X),
         "(5) mean-corrected + pplx": mean_corrected(XF)}
assert np.allclose(costs["(1) log ridge (current)"], d.cost_hat, rtol=1e-6), "current cost_hat not reproduced"

P12, rc12 = d.P.copy(), d.rc.copy()
ridgeF, _ = fit_predict(XF[d.tr], d.S[d.tr], d.C[d.tr], XF)
sources = {"1.2 (emb + d3-mini)": (P12, rc12), "B2 (emb + pplx, no d3-mini)": (ridgeF, emb_usd + pplx_usd * ev)}

print(f"held-out: gemini actual ${d.C[d.te, GEM].mean() * 1000:.3f}/1K per call")
for name, H in costs.items():
    k = GEM
    print(f"  {name:28s} gemini cost_hat mean ${H[d.te, k].mean() * 1000:.3f}; corr with actual "
          f"{np.corrcoef(np.log(H[d.te, k]), logC[d.te, k])[0, 1]:.3f}")
print()
for sname, (P, rc) in sources.items():
    print(sname)
    for cname, H in costs.items():
        d.P, d.rc, d.cost_hat = P, rc, H
        s, t, l = max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in d.THRS if t is not None
                       for l in d.LAMS), key=lambda x: x[0])
        a, c, take = d.outcome(d.te, t, l, src)
        m = d.te & ~(src[0] & (src[1] >= t))
        gem = (route(P[m], H[m], l) == GEM).mean()
        print(f"  {cname:28s} val S {s:6.2f} (t {t}, lam {l:5.1f}) | held-out acc {a:.4f} ${c:.3f}/1K "
              f"S {arena_s(a, c):6.2f} | step 2 to gemini {gem:.0%}")
