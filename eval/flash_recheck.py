"""Option C: add the d3-flash adapter back to the router (mean of emb ridge, d3-mini, d3-flash), with 1.1's decision step
(jev~~d1.3-ultra) and d3-flash's own router cost (8.39B, local_pricing.yaml). Threshold and lam chosen on val, held-out
reported, as eval/decision_select.py. No API calls."""
import json
import sys

import numpy as np

sys.argv = [sys.argv[0], "--models", "liquid/d1.3-ultra"]
import decision_select as d  # noqa: E402
from frontier import arena_s  # noqa: E402

pf = {json.loads(l)["id"]: json.loads(l)["p"] for l in open("runs/router-s1h2-flash/preds.jsonl")}
flash = np.array([[pf[i][x] if i in pf else np.nan for x in d.arms] for i in d.ids])
fi, fo = d.price(8.39)
f_rc = np.array([sum(d.tok[i]["d3-flash"][x] * fi + fo for x in d.arms) / 1e6 if e else 0.0
                 for i, e in zip(d.ids, d.va | d.te)])
src = d.step1("jev-1.14~~d1.3-ultra")
P_mini = d.P
for name, P, rc in (("emb+mini (1.1)", P_mini, d.rc),
                    ("emb+mini+flash", (2 * P_mini + flash) / 3, d.rc + f_rc)):
    d.P, d.rc = P, rc
    s, t, l = max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in d.THRS if t is not None
                   for l in d.LAMS), key=lambda x: x[0])
    acc, cost, _ = d.outcome(d.te, t, l, src)
    ah, ch, _ = d.outcome(d.te & d.hard, t, l, src)
    print(f"OPTION C {name:16s} val S {s:.2f} (t {t}, lam {l:.0f}) | held-out acc {acc:.4f} ${cost:.3f}/1K "
          f"S {arena_s(acc, cost):.2f} | hard acc {ah:.3f}")
