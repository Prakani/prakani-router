"""Option B: on lettered multiple-choice items where the decision step does not answer, the routed model answers; if
jev-1.14 and d1.3-ultra agree on an option, the routed model's letter differs, and their averaged probability for it is
>= t2, jev's letter is returned instead (the routed model's call is then a router-side cost). t2 chosen on val,
held-out reported. Base router as eval/decision_select.py (jev~~d1.3-ultra, t 0.60, lam 45). No API calls."""
import sys

import numpy as np

sys.argv = [sys.argv[0], "--lam", "45", "--models", "liquid/d1.3-ultra"]
import decision_select as d  # noqa: E402
from frontier import arena_s  # noqa: E402
from pool_report import load  # noqa: E402

has, conf, js, jc = d.step1("jev-1.14~~d1.3-ultra")
jev, d13 = d.dec["jev-1.14"], d.dec["d1.3-ultra"]
pick = d.route(d.P, d.cost_hat, 45)
n = len(d.ids)
j = np.arange(n)
take = has & (conf >= 0.60)
ev = d.va | d.te
want = {i for i, m in zip(d.ids, ev & d.mcq) if m}
letters = {a: {i: r.get("extracted") for i, r in load(a, want, d.items).items()} for a in d.arms}
agree, avgp, arm_letter = np.zeros(n, bool), np.zeros(n), np.array([None] * n, dtype=object)
for k, i in enumerate(d.ids):
    if has[k] and i in want:
        a, b = jev[i]["extracted"], d13[i]["extracted"]
        agree[k] = a == b
        avgp[k] = (jev[i]["probabilities"].get(a, 0) + d13[i]["probabilities"].get(a, 0)) / 2
        arm_letter[k] = letters[d.arms[pick[k]]].get(i)
base_s = np.where(take, js, d.S[j, pick])
cost = np.where(take, jc, d.C[j, pick] + d.rc + jc)  # override changes the answer, not the cost (all calls made)


def run(m, t2):
    flip = m & ~take & agree & (avgp >= t2) & np.array([x is not None for x in arm_letter]) & \
        np.array([x != jev[i]["extracted"] if h else False for x, i, h in zip(arm_letter, d.ids, has)])
    s = np.where(flip, js, base_s)
    return s[m].mean(), cost[m].mean() * 1000, flip[m].sum()


print("\noption B (multiple-choice vote over the routed model's answer)")
for name, m in (("val", d.va), ("held-out", d.te)):
    a0, c0, _ = run(m, 2.0)
    print(f"  {name:8s} no vote: acc {a0:.4f} ${c0:.3f}/1K S {arena_s(a0, c0):.2f}")
grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
best = max(grid, key=lambda t: arena_s(*run(d.va, t)[:2]))
for t in grid:
    va, te = run(d.va, t), run(d.te, t)
    mark = " <- chosen on val" if t == best else ""
    print(f"  t2 {t:.1f}: val acc {va[0]:.4f} S {arena_s(*va[:2]):.2f} ({va[2]} flips) | held-out acc {te[0]:.4f} "
          f"S {arena_s(*te[:2]):.2f} ({te[2]} flips){mark}")
m = ev & d.mcq & ~take
print(f"  eval MC items not taken by step 1: {m.sum()}; routed answer differs from agreeing decision models on "
      f"{sum(1 for k in np.where(m & agree)[0] if arm_letter[k] is not None and arm_letter[k] != jev[d.ids[k]]['extracted'])}")
