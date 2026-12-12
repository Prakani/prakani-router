"""R1 (step 1 on label items) with submit/label_detect.py deciding eligibility instead of the task tag. A label item
is eligible when the detector returns its exact label set, for (a) our template and (b) one random holdout phrasing
per item (eval/label_detect_check.py). A wrong-set detection would be scored as a wrong answer (none occur). Also:
the 1 non-label detection in all our items stays with the router here (it is not in val/held-out). No API calls."""
import contextlib
import io
import random
import sys

sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
    import label_detect_check as L  # noqa: E402
import numpy as np  # noqa: E402
from frontier import arena_s  # noqa: E402

d = r.d
d.C, d.cost_hat = r.C_new, r.H_new
task = np.array([d.items[i]["task"] for i in d.ids])
rng = random.Random(7)


def eligible(make):
    ok = set()
    for it in L.lab:
        got = L.detect(make(it))
        if got is not None and sorted(x.lower() for x in got) == sorted(x.lower() for x in it["labels"]):
            ok.add(it["id"])
    return np.array([i in ok for i in d.ids])


variants = {"task tag (R1 as simulated before)": task == "label",
            "detector, our template": eligible(L.render),
            "detector, random holdout phrasing": eligible(
                lambda it: L.body(it) + "\n\n" + rng.choice(L.HOLDOUT)(it["labels"]))}
d.mcq = task == "mcq"
s0, t0, l0 = max(((arena_s(*d.outcome(d.va, t, l, d.step1("jev-1.14~~d1.3-ultra"))[:2]), t, l)
                  for t in d.THRS if t is not None for l in d.LAMS))
src = d.step1("jev-1.14~~d1.3-ultra")
a, c, _ = d.outcome(d.te, t0, l0, src)
print(f"  {'1.1 (mcq only)':40s} val S {s0:.2f} | held-out acc {a:.4f} ${c:.3f} S {arena_s(a, c):.2f}")
for name, lab in variants.items():
    d.mcq = (task == "mcq") | lab
    src = d.step1("jev-1.14~~d1.3-ultra")
    s, t, l = max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in d.THRS if t is not None for l in d.LAMS))
    a, c, take = d.outcome(d.te, t, l, src)
    print(f"  {name:40s} val S {s:.2f} | held-out acc {a:.4f} ${c:.3f} S {arena_s(a, c):.2f} | t {t} lam {l:.1f} "
          f"| label items eligible {lab[task == 'label'].mean():.0%}")
