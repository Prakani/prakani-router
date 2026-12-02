"""Does escalating d3's hardest items to a reasoning arm beat the best single arm?

The strong arm was run only on the hardest 20% of val and held-out items (by d3's predicted score for the cheap arm),
so the escalation share q is limited to <= 20%. Per default arm (each pool arm in turn) and strong arm, q is chosen on
val; held-out reports the result against the best single arm (chosen on val), with a paired bootstrap interval.
"""

import argparse
import json

import numpy as np

from eval_common import arena_s_of
from frontier import arena_s
from pool_report import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="router data (build/router_data.py)")
    ap.add_argument("--preds", required=True, help="d3 preds.jsonl")
    ap.add_argument("--strong", required=True, help="pool run of the escalation arm")
    ap.add_argument("--cheap", default="deepseek/deepseek-v4-flash", help="arm whose predicted score ranks difficulty")
    ap.add_argument("--items", default="data/items.jsonl")
    a = ap.parse_args()
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(a.data)}
    preds = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(a.preds)}
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    strong = load(a.strong, set(rows), items)
    arms = list(next(iter(rows.values()))["scores"])
    names = [x.split("/")[-1] for x in arms]

    def arrays(part):
        ids = [i for i, r in rows.items() if r["part"] == part]
        S = np.array([[rows[i]["scores"][x] for x in arms] for i in ids])
        C = np.array([[rows[i]["costs"][x] for x in arms] for i in ids])
        d = np.array([preds[i][a.cheap] for i in ids])
        hs = np.array([strong[i]["score"] if i in strong else np.nan for i in ids])
        hc = np.array([strong[i]["routerarena_usd"] if i in strong else np.nan for i in ids])
        return ids, S, C, d, hs, hc

    va, te = arrays("val"), arrays("heldout")
    for part, (ids, S, C, d, hs, hc) in (("val", va), ("held-out", te)):
        hard = ~np.isnan(hs)
        print(f"{part}: {len(ids)} items, {hard.sum()} run on the strong arm")
        print("  on those items: " + ", ".join(f"{n} {S[hard, k].mean():.3f}" for k, n in enumerate(names))
              + f", strong {hs[hard].mean():.3f} (${hc[hard].mean() * 1000:.2f}/1K vs "
              + ", ".join(f"${C[hard, k].mean() * 1000:.2f}" for k in range(len(arms))) + ")")

    def policy(arr, k, thr):
        ids, S, C, d, hs, hc = arr
        esc = (d < thr) & ~np.isnan(hs)
        s = np.where(esc, np.nan_to_num(hs), S[:, k])
        c = np.where(esc, np.nan_to_num(hc), C[:, k])
        return s, c, esc

    k_best = int(np.argmax([arena_s_of(va[1][:, k], va[2][:, k]) for k in range(len(arms))]))
    _, Ste, Cte, dte, _, _ = te
    ref = arena_s_of(Ste[:, k_best], Cte[:, k_best])
    print(f"\nheld-out, best single arm chosen on val: {names[k_best]} S {ref:.1f}")
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(Ste), len(Ste)) for _ in range(2000)]
    for k in range(len(arms)):
        best = None
        for q in np.arange(0, 0.201, 0.01):
            thr = np.quantile(va[3], q) + 1e-9 if q > 0 else -1
            sv = arena_s_of(*policy(va, k, thr)[:2])
            if best is None or sv > best[0]:
                best = (sv, q, thr)
        _, q, thr = best
        s, c, esc = policy(te, k, thr)
        S_ = arena_s_of(s, c)
        diff = [arena_s(s[b].mean(), c[b].mean() * 1000) - arena_s(Ste[b, k_best].mean(), Cte[b, k_best].mean() * 1000)
                for b in boots]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f"  {names[k]:24s} alone S {arena_s_of(Ste[:, k], Cte[:, k]):5.1f}  + escalate {q:4.0%} (val) -> "
              f"score {s.mean():.3f} ${c.mean() * 1000:.3f}/1K S {S_:5.1f}  vs best single {S_ - ref:+.1f} "
              f"[{lo:+.1f}, {hi:+.1f}]  ({esc.mean():.0%} escalated)")
        grid = [(arena_s_of(*policy(te, k, (np.quantile(te[3], q) + 1e-9) if q > 0 else -1)[:2]), q)
                for q in np.arange(0, 0.201, 0.02)]
        print("      held-out grid (diagnostic): " + " ".join(f"{q:.0%}:{v:.1f}" for v, q in grid))


if __name__ == "__main__":
    main()
