"""Phase B2: pplx-decider-v1.3 question probabilities as routing features (docs/experiments.md 2026-12-11).

(a) features added to the embedding ridge's input, P = mean(ridge, d3-mini) as in 1.1;
(b) d3-mini replaced: P = ridge on embedding + features; router cost = embedding + pplx call (no d3-mini);
(c) as (b) with the embedding ridge alone (no features), for reference.
On the 1.2 candidate (step 1 on lettered + label items, 4 arms, 2026-12-08 prices). t and lam chosen on val,
held-out reported. No API calls.
"""
import contextlib
import io
import json
import sys

sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402

from baseline import fit_predict  # noqa: E402
from frontier import arena_s  # noqa: E402

sys.path.insert(0, "callers")
from decider_features import QUESTIONS  # noqa: E402

d = r.d
d.C, d.cost_hat = r.C_new, r.H_new
task = np.array([d.items[i]["task"] for i in d.ids])
d.mcq = np.isin(task, ["mcq", "label"])
src = d.step1("jev-1.14~~d1.3-ultra")

rows = {x["id"]: x for x in map(json.loads, open("data/pool/perplexity__pplx-decider-v1.3:free__features.jsonl"))
        if x.get("ok")}
cols = [(q, c) for q, spec in QUESTIONS.items() for c in spec["criteria"]]
F = np.array([[rows[i]["probabilities"][q].get(c, 0.0) for q, c in cols] for i in d.ids])
pplx_usd = np.array([rows[i]["routerarena_usd"] for i in d.ids])
print(f"features: {len(cols)} per item, {len(rows)} items; pplx call ${pplx_usd[d.va | d.te].mean() * 1000:.4f}/1K "
      f"vs d3-mini + emb ${d.rc[d.va | d.te].mean() * 1000:.4f}/1K")
ev = d.va | d.te
emb_usd = np.array([d.tok[i]["embeddinggemma-2"] * d.pe_in / 1e6 if e else 0.0 for i, e in zip(d.ids, ev)])

# how well do the answers track the item's task and difficulty? (descriptive)
kind = np.array([rows[i]["choices"]["kind"] for i in d.ids])
for t in sorted(set(task)):
    m = ev & (task == t)
    top = {k: (kind[m] == k).mean() for k in set(kind[m])}
    print(f"  {t:10s} pplx kind: " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(top.items(), key=lambda x: -x[1])[:3]))
diff = np.array([rows[i]["choices"]["difficulty"] for i in d.ids])
for lv in ("easy", "medium", "hard"):
    m = ev & (diff == lv)
    print(f"  pplx difficulty {lv:6s} {m.sum() / ev.sum():5.1%} of items; gemini acc {d.S[m, 3].mean():.3f}, "
          f"v4-flash acc {d.S[m, 0].mean():.3f}")


def best(P, rc):
    d.P, d.rc = P, rc
    s, t, l = max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in d.THRS if t is not None
                   for l in d.LAMS), key=lambda x: x[0])
    a, c, _ = d.outcome(d.te, t, l, src)
    return f"val S {s:6.2f} (t {t}, lam {l:5.1f}) | held-out acc {a:.4f} ${c:.3f}/1K S {arena_s(a, c):6.2f}"


P0, rc0 = d.P.copy(), d.rc.copy()
d3 = 2 * P0 - d.base_s
print(f"  {'1.2 candidate (emb + d3-mini)':44s} " + best(P0, rc0))
for w in (1.0, 3.0):
    Xa = np.c_[d.X, w * F]
    ridge, _ = fit_predict(Xa[d.tr], d.S[d.tr], d.C[d.tr], Xa)
    print(f"  {f'(a) + pplx features, scale {w:.0f}':44s} " + best((ridge + d3) / 2, rc0))
    print(f"  {f'(b) no d3-mini: emb + pplx ridge, scale {w:.0f}':44s} " + best(ridge, emb_usd + pplx_usd * ev))
print(f"  {'(c) no d3-mini: emb ridge alone':44s} " + best(d.base_s, emb_usd))
