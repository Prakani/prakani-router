"""Staged check: thinkingmachines/inkling-2-small as a fifth arm of 1.1's router (decision step jev~~d1.3-ultra, emb +
d3-mini for the 4 arms, router cost counted), without labelling the train items or retraining d3-mini.

inkling is labelled on val and held-out only (callers/pool.py, reasoning effort minimal), so its P(correct) and cost
come from embedding ridges fitted on val: out-of-fold (GroupKFold 5, by item group) for val items, fitted on all of
val for held-out items. The 4 arms are unchanged. Threshold and cost weight are chosen on val, held-out reported.
This understates a fully trained fifth arm (559 ridge items instead of 4,296, no d3-mini). No API calls."""
import json
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

sys.argv = [sys.argv[0], "--models", "liquid/d1.3-ultra"]
import decision_select as d  # noqa: E402
from baseline import fit_predict  # noqa: E402
from frontier import arena_s  # noqa: E402

PIN, POUT = 0.15, 0.50  # OpenRouter list price, USD per M (what a PR would add to model_cost.json)
ink = {}
for l in open("data/pool/thinkingmachines__inkling-2-small__cheapest.jsonl"):
    r = json.loads(l)
    if r.get("ok"):
        ink[r["id"]] = r
ev = d.va | d.te
have = np.array([i in ink for i in d.ids])
missing = int((ev & ~have).sum())
si = np.array([ink[i]["score"] if i in ink else np.nan for i in d.ids])
ci = np.array([(ink[i]["input_tokens"] * PIN + ink[i]["output_tokens"] * POUT) / 1e6 if i in ink else np.nan
               for i in d.ids])
groups = np.array([json.loads(l)["group"] for l in open(d.a.data)])

# inkling ridges: out-of-fold on val, fitted on all of val for held-out
ps, pc = np.full(len(d.ids), np.nan), np.full(len(d.ids), np.nan)
v = np.where(d.va & have)[0]
for tr, te in GroupKFold(5).split(v, groups=groups[v]):
    a, b = fit_predict(d.X[v[tr]], si[v[tr], None], ci[v[tr], None], d.X[v[te]])
    ps[v[te]], pc[v[te]] = a[:, 0], b[:, 0]
h = np.where(d.te & have)[0]
a, b = fit_predict(d.X[v], si[v, None], ci[v, None], d.X[h])
ps[h], pc[h] = a[:, 0], b[:, 0]

src = d.step1("jev-1.14~~d1.3-ultra")
P4, H4, S4, C4 = d.P, d.cost_hat, d.S, d.C
keep = ev & have  # items both variants are scored on
print(f"inkling labelled on {int(keep.sum())} val/held-out items ({missing} missing); "
      f"val {int((keep & d.va).sum())}, held-out {int((keep & d.te).sum())}")
for name, P, H, S, C in (("4 arms (1.1)", P4, H4, S4, C4),
                         ("4 arms + inkling", np.c_[P4, ps], np.c_[H4, pc], np.c_[S4, si], np.c_[C4, ci])):
    d.P, d.cost_hat, d.S, d.C = P, H, S, C
    s, t, l = max(((arena_s(*d.outcome(d.va & keep, t, l, src)[:2]), t, l) for t in d.THRS if t is not None
                   for l in d.LAMS), key=lambda x: x[0])
    acc, cost, _ = d.outcome(d.te & keep, t, l, src)
    ah, ch, _ = d.outcome(d.te & keep & d.hard, t, l, src)
    m = d.te & keep
    from baseline import route
    pick = route(P[m], H[m], l)
    share = (pick == 4).mean() if P.shape[1] == 5 else 0.0
    print(f"  {name:18s} val S {s:.2f} (t {t}, lam {l:.0f}) | held-out acc {acc:.4f} ${cost:.3f}/1K "
          f"S {arena_s(acc, cost):.2f} | hard acc {ah:.3f} ${ch:.3f}/1K | inkling routed {share:.0%} (before step 1)")

# like for like: every arm scored by embedding ridges only (the 4 arms' ridges fitted on train, as in 1.1's mix)
print("ridge only for every arm:")
for name, P, H, S, C in (("4 arms", d.base_s, H4, S4, C4),
                         ("4 arms + inkling", np.c_[d.base_s, ps], np.c_[H4, pc], np.c_[S4, si], np.c_[C4, ci])):
    d.P, d.cost_hat, d.S, d.C = P, H, S, C
    s, t, l = max(((arena_s(*d.outcome(d.va & keep, t, l, src)[:2]), t, l) for t in d.THRS if t is not None
                   for l in d.LAMS), key=lambda x: x[0])
    acc, cost, _ = d.outcome(d.te & keep, t, l, src)
    pick = route(P[d.te & keep], H[d.te & keep], l)
    print(f"  {name:18s} val S {s:.2f} (t {t}, lam {l:.0f}) | held-out acc {acc:.4f} ${cost:.3f}/1K "
          f"S {arena_s(acc, cost):.2f} | inkling routed {(pick == 4).mean() if P.shape[1] == 5 else 0:.0%}")
