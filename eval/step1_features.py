"""Step-1 confidence as router features (docs/experiments.md 2026-12-11). No API calls."""
import contextlib
import io
import sys

sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402

from baseline import fit_predict  # noqa: E402
from frontier import arena_s  # noqa: E402

d = r.d
d.C, d.cost_hat = r.C_new, r.H_new
task = np.array([d.items[i]["task"] for i in d.ids])
d.mcq = np.isin(task, ["mcq", "label"])
src = d.step1("jev-1.14~~d1.3-ultra")
J, D = d.dec["jev-1.14"], d.dec["d1.3-ultra"]

F = np.zeros((len(d.ids), 7))
for k, i in enumerate(d.ids):
    if d.mcq[k] and i in J and i in D:
        pj, pd = J[i]["probabilities"], D[i]["probabilities"]
        avg = np.array(sorted(((pj.get(o, 0) + pd.get(o, 0)) / 2 for o in set(pj) | set(pd)), reverse=True))
        q = avg / max(avg.sum(), 1e-9)
        F[k] = [1.0, max(pj.values()), max(pd.values()), avg[0], avg[0] - (avg[1] if len(avg) > 1 else 0),
                -(q * np.log(q + 1e-12)).sum(), float(J[i]["extracted"] == max(pd, key=pd.get))]
print(f"items with step-1 features: {int(F[:, 0].sum())} of {len(d.ids)}")


def best(P):
    d.P = P
    s, t, l = max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in d.THRS if t is not None
                   for l in d.LAMS), key=lambda x: x[0])
    a, c, _ = d.outcome(d.te, t, l, src)
    m = d.te & d.mcq
    am, cm, _ = d.outcome(m, t, l, src)
    return f"val S {s:6.2f} (t {t}, lam {l:5.1f}) | held-out acc {a:.4f} ${c:.3f}/1K S {arena_s(a, c):6.2f} " \
           f"| held-out mcq+label acc {am:.4f} ${cm:.3f}"


d3 = 2 * d.P - d.base_s  # P = mean(ridge, d3)
P0 = d.P.copy()
for w in (1.0, 3.0):
    Xa = np.c_[d.X, w * F]
    ridge, _ = fit_predict(Xa[d.tr], d.S[d.tr], d.C[d.tr], Xa)
    print(f"  + step-1 features (scale {w:.0f})   " + best((ridge + d3) / 2))
print(f"  1.2 candidate              " + best(P0))
