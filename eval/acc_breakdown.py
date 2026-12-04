"""Where does Prakani Router 1.1 lose accuracy on our own data? Per task, on val + held-out: share of items, the
router's accuracy, the oracle accuracy (best of the four arms and the decision step, per item) and the accuracy of
each arm alone. No RouterArena data. Same router as eval/decision_select.py (jev~~d1.3-ultra, t 0.60, lam 45)."""
import json
import sys

import numpy as np

sys.argv = [sys.argv[0], "--lam", "45", "--models", "liquid/d1.3-ultra"]
import decision_select as d  # noqa: E402  (runs its report; we reuse its arrays)

src = d.step1("jev-1.14~~d1.3-ultra")
has, conf, js, jc = src
ev = d.va | d.te
pick = d.route(d.P, d.cost_hat, 45)
j = np.arange(len(d.ids))
take = has & (conf >= 0.60)
s = np.where(take, js, d.S[j, pick])
oracle = np.maximum(d.S.max(1), np.where(has, js, 0))
task = np.array([d.items[i]["task"] for i in d.ids])
hard = d.hard
print(f"\n{'segment':22s} {'share':>6s} {'router':>7s} {'oracle':>7s}  " + "  ".join(f"{a.split('/')[-1][:14]:>14s}" for a in d.arms)
      + "   lost vs oracle (points of total)")
segs = [(t, ev & (task == t) & ~hard) for t in sorted(set(task))] + [("hard (all tasks)", ev & hard), ("ALL", ev)]
for name, m in segs:
    if not m.any():
        continue
    arms = "  ".join(f"{d.S[m, k].mean():14.3f}" for k in range(len(d.arms)))
    lost = (oracle[m] - s[m]).sum() / ev.sum() * 100
    print(f"{name:22s} {m.sum() / ev.sum():6.1%} {s[m].mean():7.3f} {oracle[m].mean():7.3f}  {arms}   {lost:5.2f}")
share = {a: (pick[ev & ~take] == k).mean() for k, a in enumerate(d.arms)}
print("routed picks:", {a.split('/')[-1]: f"{v:.0%}" for a, v in share.items()}, f"; decision step takes {take[ev].mean():.0%}")
