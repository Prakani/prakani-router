"""Free checks of two proposals in gemini-review.md, on our own data (see docs/experiments.md 2026-12-11).

R1: step 1 (decision models) also on label items; variant with bison-1 as a third voter.
R2: cost-ridge bias (exp of a log-cost ridge is a geometric mean); per-arm factor fitted on train.
1.1 at RouterArena 2026-12-08 prices; t and lam chosen on val, held-out reported. No API calls.
"""
import io
import contextlib
import sys

sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402
from frontier import arena_s  # noqa: E402

d = r.d
d.C, d.cost_hat = r.C_new, r.H_new
task = np.array([d.items[i]["task"] for i in d.ids])
d.dec["bison-1"] = d.load(d.out_path("baseten/bison-1"))


def step1_3(own="jev-1.14", voters=("d1.3-ultra", "bison-1")):
    """Average of three deciders' option probabilities; answers only when the best option is jev's own choice."""
    ms = [own, *voters]
    has = d.mcq & np.array([all(i in d.dec[m] for m in ms) for i in d.ids])
    conf, sc, cost = np.zeros(len(d.ids)), np.zeros(len(d.ids)), np.zeros(len(d.ids))
    for k, i in enumerate(d.ids):
        if not has[k]:
            continue
        ps = [d.dec[m][i]["probabilities"] for m in ms]
        opts = set().union(*ps)
        avg = {o: sum(p.get(o, 0) for p in ps) / len(ps) for o in opts}
        best = max(avg, key=avg.get)
        conf[k] = avg[best] if best == d.dec[own][i]["extracted"] else 0.0
        sc[k] = float(best == d.items[i]["answer"])
        cost[k] = sum(d.dec[m][i]["routerarena_usd"] for m in ms)
    return has, conf, sc, cost


def best(src):
    return max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in d.THRS if t is not None for l in d.LAMS),
               key=lambda x: x[0])


def show(label, src):
    s, t, l = best(src)
    a, c, take = d.outcome(d.te, t, l, src)
    print(f"  {label:46s} t {t:.2f} lam {l:6.1f} | val S {s:6.2f} | held-out acc {a:.4f} ${c:.3f}/1K "
          f"S {arena_s(a, c):6.2f} | step 1 answers {take:.0%}")


def step1_variants():
    d.mcq = task == "mcq"
    show("step 1 on mcq (1.1)", d.step1("jev-1.14~~d1.3-ultra"))
    show("step 1 on mcq, + bison-1 voter", step1_3())
    d.mcq = np.isin(task, ["mcq", "label"])
    show("R1: step 1 on mcq + label", d.step1("jev-1.14~~d1.3-ultra"))
    show("R1: step 1 on mcq + label, + bison-1 voter", step1_3())


print("R1, step 1 on label items (cost ridges as in 1.1):")
step1_variants()

print("\nR2, mean cost per 1K: predicted (exp of log ridge) vs actual")
for k, a in enumerate(d.arms):
    print(f"  {a:30s} train {d.cost_hat[d.tr, k].mean() * 1e3:.3f} vs {d.C[d.tr, k].mean() * 1e3:.3f} | "
          f"held-out {d.cost_hat[d.te, k].mean() * 1e3:.3f} vs {d.C[d.te, k].mean() * 1e3:.3f}")
f = d.C[d.tr].mean(0) / d.cost_hat[d.tr].mean(0)
print("  per-arm factor (train): " + ", ".join(f"{a.split('/')[-1]} {x:.2f}" for a, x in zip(d.arms, f)))
d.cost_hat = d.cost_hat * f
print("\nR2: cost ridges rescaled per arm, then the same variants:")
step1_variants()
