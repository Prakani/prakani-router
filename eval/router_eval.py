"""Compare routers on the held-out rows of a router data file (build/router_data.py).

Routers: every single arm; the embedding baseline (ridge on embeddinggemma, eval/baseline.py) fitted on "train";
each d3 prediction file given (train/train_router.py preds.jsonl). Everything chosen is chosen on "val": the routing
penalty lam and the best single arm. Expected cost per arm comes from a ridge on embeddings fitted on "train" (the
same for every router), so routers differ only in their score predictions.

Reported on held-out: score, cost per 1K, S; S with cost ignored (accuracy only); AUC of each arm's predicted score
for its correctness (binary tasks); and the AUC on items where two arms disagree, for which of the two is right
(averaged over arm pairs, weighted by the number of disagreements). That last number is the routing signal itself:
0.5 means the router cannot tell which model wins when they differ.

Escalation policy (a second rule per router): call the cheapest arm unless its predicted score is below a threshold,
then call one stronger arm. The strong arm and the threshold (a quantile of the cheap arm's predicted score) are
chosen on val. It uses only the difficulty signal, which is what the routers learn (per-arm AUC well above 0.5).
"""

import argparse
import itertools
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from baseline import LAMS, embed, fit_predict, realised, route
from frontier import arena_s, frontier


def disagreement_auc(S, P, binary):
    num = den = 0.0
    for a, b in itertools.combinations(range(S.shape[1]), 2):
        d = S[binary, a] - S[binary, b]
        m = d != 0
        if m.sum() < 10 or len(set(d[m] > 0)) < 2:
            continue
        num += roc_auc_score(d[m] > 0, (P[binary, a] - P[binary, b])[m]) * m.sum()
        den += m.sum()
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--preds", nargs="*", default=[], help="d3 preds.jsonl files")
    ap.add_argument("--emb-cache", default="data/emb/embeddinggemma-2.npz")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data)]
    arms = list(rows[0]["scores"])
    names = [x.split("/")[-1] for x in arms]
    part = np.array([r["part"] for r in rows])
    ids = [r["id"] for r in rows]
    S = np.array([[r["scores"][x] for x in arms] for r in rows])
    C = np.array([[r["costs"][x] for x in arms] for r in rows])
    binary = np.array([r["task"] != "translate" for r in rows])
    X = embed(None, ids, None, a.emb_cache)
    tr, va, te = part == "train", part == "val", part == "heldout"
    print(f"rows: train {tr.sum()}, val {va.sum()}, held-out {te.sum()}; arms: {', '.join(names)}\n")

    # expected cost per arm (shared by all routers) and the baseline's score predictions
    base_s, cost_hat = fit_predict(X[tr], S[tr], C[tr], X)
    routers = {"embedding baseline": base_s}
    for path in a.preds:
        p = {}
        for l in open(path):
            r = json.loads(l)
            p[r["id"]] = [r["p"][x] for x in arms]
        P = np.full_like(S, np.nan)
        for i, x in enumerate(ids):
            if x in p:
                P[i] = p[x]
        routers[f"d3 {path.split('/')[-2]}"] = P

    def s_of(mask, pick):
        return arena_s(*realised(S[mask], C[mask], pick))

    single_val = [s_of(va, np.full(va.sum(), k)) for k in range(len(arms))]
    k_best = int(np.argmax(single_val))
    print(f"held-out (best single arm chosen on val: {names[k_best]})")
    print(f"  {'router':34s} {'score':>6s} {'$/1K':>7s} {'S':>6s} {'vs best':>8s} {'95% interval':>15s}"
          f" {'acc-only':>9s} {'AUC':>6s} {'disagree AUC':>13s}")
    i_te = np.where(te)[0]
    ref_pick = np.full(len(i_te), k_best)
    s_ref = s_of(te, ref_pick)
    for k in range(len(arms)):
        acc, cost = realised(S[te], C[te], np.full(len(i_te), k))
        print(f"  {'only ' + names[k]:34s} {acc:6.3f} {cost:7.3f} {arena_s(acc, cost):6.1f} "
              f"{arena_s(acc, cost) - s_ref:+8.1f}")
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(i_te), len(i_te)) for _ in range(1000)]
    for name, P in routers.items():
        lam = max(LAMS, key=lambda l: s_of(va, route(P[va], cost_hat[va], l)))
        pick = route(P[te], cost_hat[te], lam)
        acc, cost = realised(S[te], C[te], pick)
        j = np.arange(len(i_te))
        rs, rc, bs, bc = S[te][j, pick], C[te][j, pick], S[te][:, k_best], C[te][:, k_best]
        d = [arena_s(rs[b].mean(), rc[b].mean() * 1000) - arena_s(bs[b].mean(), bc[b].mean() * 1000) for b in boots]
        lo, hi = np.percentile(d, [2.5, 97.5])
        acc_only = S[te][j, P[te].argmax(1)].mean()
        bt = binary[te]
        auc = np.mean([roc_auc_score(S[te][bt, k] >= 0.5, P[te][bt, k]) for k in range(len(arms))])
        dauc = disagreement_auc(S[te], P[te], bt)
        print(f"  {name:34s} {acc:6.3f} {cost:7.3f} {arena_s(acc, cost):6.1f} {arena_s(acc, cost) - s_ref:+8.1f} "
              f"[{lo:+5.1f}, {hi:+5.1f}] {acc_only:9.3f} {auc:6.3f} {dauc:13.3f}   lam {lam:.0f}")
        # escalation: cheapest arm by default, the hardest items (by its predicted score) to one stronger arm
        cheap = int(np.argmin(C[tr].mean(0)))
        best_e = None
        for strong in range(len(arms)):
            if strong == cheap:
                continue
            for q in np.arange(0.0, 0.61, 0.025):
                thr = np.quantile(P[va][:, cheap], q) if q > 0 else -1
                pv = np.where(P[va][:, cheap] < thr, strong, cheap)
                sv = s_of(va, pv)
                if best_e is None or sv > best_e[0]:
                    best_e = (sv, strong, thr, q)
        _, strong, thr, q = best_e
        pick = np.where(P[te][:, cheap] < thr, strong, cheap)
        acc, cost = realised(S[te], C[te], pick)
        rs, rc = S[te][j, pick], C[te][j, pick]
        d = [arena_s(rs[b].mean(), rc[b].mean() * 1000) - arena_s(bs[b].mean(), bc[b].mean() * 1000) for b in boots]
        lo, hi = np.percentile(d, [2.5, 97.5])
        label = f"  escalate {q:.0%} to {names[strong][:12]}"
        print(f"  {label:34s} {acc:6.3f} {cost:7.3f} {arena_s(acc, cost):6.1f} {arena_s(acc, cost) - s_ref:+8.1f} "
              f"[{lo:+5.1f}, {hi:+5.1f}]   (escalated {np.mean(pick == strong):.0%} of held-out)")
    lam, acc, cost, s = max(frontier(S[te], C[te]), key=lambda r: r[3])
    print(f"  {'frontier (perfect knowledge)':34s} {acc:6.3f} {cost:7.3f} {s:6.1f} {s - s_ref:+8.1f}"
          f"{'':17s} {S[te].max(1).mean():9.3f}")
    print(f"\n  accuracy-only reference: best single arm on held-out {S[te].mean(0).max():.3f}")


if __name__ == "__main__":
    main()
