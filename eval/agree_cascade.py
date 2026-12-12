"""1.2 accuracy: agreement cascade, simulated from labelled answers (no API calls). See docs/experiments.md 2026-12-11.

After step 1 (jev-1.14~~d1.3-ultra, t 0.60), two cheap arms answer; when their normalised extracted answers match,
one of them is returned, otherwise gemini-3.8-flash's. Prices: RouterArena 2026-12-08.
  (a) pure cascade: pay both cheap arms always, gemini on disagreement, no router call
  (b) 1.1 router (lam chosen on val); when it picks a cheap arm and the pair disagrees, escalate to gemini
"""
import io
import contextlib
import json
import re
import sys
import unicodedata

sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402
from frontier import arena_s  # noqa: E402

d = r.d
d.C, d.cost_hat = r.C_new, r.H_new
has, conf, js, jc = r.src
take = has & (conf >= 0.60)
A = {a.split("/")[-1]: k for k, a in enumerate(d.arms)}
G = A["gemini-3.8-flash"]
task = np.array([d.items[i]["task"] for i in d.ids])


def norm(x):
    if x is None:
        return None
    x = unicodedata.normalize("NFKC", str(x)).strip().lower()
    x = re.sub(r"\\boxed\{(.*)\}", r"\1", x)
    x = re.sub(r"[\s$\\{}]|\\text|\\mathrm|^the answer is", "", x).rstrip(".")
    try:
        return f"{float(x.replace(',', '')):.6g}"
    except ValueError:
        return x


ext = {}
for arm, f in r.POOL.items():
    rows = r.tokens(f)
    ext[arm.split("/")[-1]] = [norm(rows[i].get("extracted")) if i in rows else None for i in d.ids]


def agree(a, b):
    return np.array([x is not None and x != "" and x == y and t != "translation"
                     for x, y, t in zip(ext[a], ext[b], task)])


def finish(m, s, c):
    s = np.where(take, js, s)[m]
    c = np.where(take, jc, c + jc)[m]
    return s.mean(), c.mean() * 1000


def pure(m, a, b):
    ag = agree(a, b)
    s = np.where(ag, d.S[:, A[a]], d.S[:, G])
    c = d.C[:, A[a]] + d.C[:, A[b]] + np.where(ag, 0, d.C[:, G])
    return finish(m, s, c) + (1 - ag[m & ~take].mean(),)


def hybrid(m, a, b, lam):
    pick = d.route(d.P, d.cost_hat, lam)
    j = np.arange(len(d.ids))
    ag = agree(a, b)
    cheap = (pick == A[a]) | (pick == A[b])
    esc = cheap & ~ag
    s = np.where(esc, d.S[:, G], d.S[j, pick])
    # the router call is paid; a cheap pick also pays the other cheap arm (for the vote) and gemini on escalation
    other = np.where(pick == A[a], d.C[:, A[b]], d.C[:, A[a]])
    c = d.C[j, pick] + d.rc + np.where(cheap, other, 0) + np.where(esc, d.C[:, G], 0)
    return finish(m, s, c) + (esc[m & ~take].mean(),)


def report(label, f, *args):
    va, te = f(d.va, *args), f(d.te, *args)
    print(f"  {label:44s} val acc {va[0]:.4f} ${va[1]:.3f} S {arena_s(*va[:2]):6.2f} | held-out acc {te[0]:.4f} "
          f"${te[1]:.3f} S {arena_s(*te[:2]):6.2f} | to gemini {te[2]:.0%}")
    return arena_s(*va[:2])


print("agreement rate on held-out non-step-1 items, by pair:")
for a, b in [("deepseek-v4-flash", "gemma-4-31b-it"), ("deepseek-v4-flash", "deepseek-v4.1-flash"),
             ("gemma-4-31b-it", "deepseek-v4.1-flash")]:
    m = d.te & ~take
    ag = agree(a, b)
    print(f"  {a} + {b}: agree {ag[m].mean():.0%}; acc when agree {d.S[m & ag, A[a]].mean():.3f}, "
          f"gemini when disagree {d.S[m & ~ag, G].mean():.3f} vs {a} {d.S[m & ~ag, A[a]].mean():.3f}")
print("\nbaseline:")
a0 = (lambda m, lam: (*d.outcome(m, 0.60, lam, r.src)[:2], 0.0))
report("1.1 at lam 50", a0, 50.1)
print("\n(a) pure agreement cascade:")
for a, b in [("deepseek-v4-flash", "gemma-4-31b-it"), ("deepseek-v4-flash", "deepseek-v4.1-flash"),
             ("gemma-4-31b-it", "deepseek-v4.1-flash")]:
    report(f"{a[:14]} + {b[:14]}", pure, a, b)
print("\n(b) 1.1 router + escalate a cheap pick on disagreement (lam chosen on val per pair):")
for a, b in [("deepseek-v4-flash", "gemma-4-31b-it"), ("deepseek-v4-flash", "deepseek-v4.1-flash")]:
    best = max(d.LAMS, key=lambda lam: arena_s(*hybrid(d.va, a, b, lam)[:2]))
    report(f"{a[:14]} + {b[:14]}, lam {best:.1f}", hybrid, a, b, best)


def downgrade(m, a, b, lam, exp):
    """(c) the router's expensive pick (arms in exp) is replaced by the cheap pair's answer when they agree."""
    pick = d.route(d.P, d.cost_hat, lam)
    j = np.arange(len(d.ids))
    ag = agree(a, b)
    check = np.isin(pick, [A[x] for x in exp])
    keep = check & ag
    s = np.where(keep, d.S[:, A[a]], d.S[j, pick])
    c = d.rc + np.where(check, d.C[:, A[a]] + d.C[:, A[b]] + np.where(ag, 0, d.C[j, pick]), d.C[j, pick])
    return finish(m, s, c) + (keep[m & ~take].mean(),)


print("\n(c) 1.1 router; an expensive pick is replaced by the cheap pair's agreed answer (lam chosen on val; last "
      "column = share of items answered by the pair instead):")
for exp in (["gemini-3.8-flash"], ["gemini-3.8-flash", "deepseek-v4.1-flash"]):
    for a, b in [("deepseek-v4-flash", "gemma-4-31b-it")]:
        best = max(d.LAMS, key=lambda lam: arena_s(*downgrade(d.va, a, b, lam, exp)[:2]))
        report(f"{'+'.join(x[:6] for x in exp)}, lam {best:.1f}", downgrade, a, b, best, exp)
        report(f"{'+'.join(x[:6] for x in exp)}, lam 50.1", downgrade, a, b, 50.1, exp)
