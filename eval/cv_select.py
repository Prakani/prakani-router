"""Candidate selection by 5-fold cross-validation over train + val (docs/experiments.md 2026-12-12).

Out-of-fold P(correct) and cost for every train + val row, per candidate; t and lam chosen on the pooled out-of-fold
S; paired group bootstrap of each candidate's S against the emb-ridge router. Then each candidate refitted on all of
train + val and reported on held-out at its CV-chosen t, lam. d3-mini-free candidates only. No API calls.

    ROUTER_DATA_ARGS="--data data/router_s1h2c_4arms.jsonl --tokens data/arena/router_tokens_c.jsonl \
        --preds runs/router-s1h2c-mini/preds.jsonl" python eval/cv_select.py
"""
import contextlib
import io
import json
import sys

sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

from baseline import ALPHAS  # noqa: E402
from frontier import arena_s  # noqa: E402

sys.path.insert(0, "callers")
from decider_features import QUESTIONS  # noqa: E402

d = r.d
C, S, X = r.C_new, d.S, d.X
A = S.shape[1]
logC = np.log(C + 1e-9)
task = np.array([d.items[i]["task"] for i in d.ids])
d.mcq = np.isin(task, ["mcq", "label"])
has, conf, js, jc = d.step1("jev-1.14~~d1.3-ultra")
groups = np.array([row["group"] for row in d.rows])
pool = d.tr | d.va
print(f"step-1 answers on mcq/label rows: train {has[d.tr & d.mcq].mean():.2f}, val {has[d.va & d.mcq].mean():.2f}, held-out {has[d.te & d.mcq].mean():.2f}")
print(f"train + val {pool.sum()} rows ({(pool & (task == 'code')).sum()} code), held-out {d.te.sum()}")

feats = {x["id"]: x for x in map(json.loads, open("data/pool/perplexity__pplx-decider-v1.3:free__features.jsonl"))
         if x.get("ok")}
cols = [(q, c) for q, spec in QUESTIONS.items() for c in spec["criteria"]]
F = np.array([[feats[i]["probabilities"][q].get(c, 0.0) for q, c in cols] for i in d.ids])
pplx_usd = np.array([feats[i]["routerarena_usd"] for i in d.ids])
# embedding call cost: counted tokens where we have them (val, held-out), their mean elsewhere
emb_usd = np.array([d.tok[i]["embeddinggemma-2"] * d.pe_in / 1e6 if i in d.tok else np.nan for i in d.ids])
emb_usd = np.where(np.isnan(emb_usd), np.nanmean(emb_usd), emb_usd)
plen = np.log1p([len(d.items[i].get("question", "")) for i in d.ids])
XF = np.c_[X, 3.0 * F]


def ridge(Xa, fit, y):
    m = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(Xa[fit], y[fit])
    return m.predict(Xa)


def ridges(Xa, fit):
    return np.clip(ridge(Xa, fit, S), 0, 1), ridge(Xa, fit, logC)


def trees(fit):
    """Trees on inner out-of-fold emb-ridge predictions + pplx features + prompt length."""
    ps, pc = ridges(X, fit)
    oof_s, oof_c = ps.copy(), pc.copy()
    idx = np.flatnonzero(fit)
    for a, b in KFold(5, shuffle=True, random_state=0).split(idx):
        inner = np.zeros(len(fit), bool)
        inner[idx[a]] = True
        s_, c_ = ridges(X, inner)
        oof_s[idx[b]], oof_c[idx[b]] = s_[idx[b]], c_[idx[b]]
    Z = np.c_[oof_s, oof_c, F, plen]
    Z[~fit] = np.c_[ps, pc, F, plen][~fit]

    def gb(y):
        return np.mean([HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                      min_samples_leaf=30, l2_regularization=1.0,
                                                      early_stopping=True, validation_fraction=0.15,
                                                      random_state=s).fit(Z[fit], y[fit]).predict(Z)
                        for s in range(3)], 0)
    return (np.clip(np.stack([gb(S[:, k]) for k in range(A)], 1), 0, 1),
            np.stack([gb(logC[:, k]) for k in range(A)], 1))


def candidates(fit):
    es, ec = ridges(X, fit)
    fs, fc = ridges(XF, fit)
    ts, tc = trees(fit)
    rc_e, rc_p = emb_usd, emb_usd + pplx_usd
    return {"emb ridge": (es, ec, rc_e),
            "emb + pplx ridge": (fs, fc, rc_p),
            "trees": (ts, tc, rc_p),
            "trees P, ridge cost": (ts, ec, rc_p),
            "mean(trees, emb ridge), ridge cost": ((ts + es) / 2, ec, rc_p)}


# out-of-fold predictions over train + val
oof = {}
pidx = np.flatnonzero(pool)
for k, (a, b) in enumerate(GroupKFold(5).split(pidx, groups=groups[pidx])):
    fit = np.zeros(len(d.ids), bool)
    fit[pidx[a]] = True
    for name, (P, logH, rc) in candidates(fit).items():
        o = oof.setdefault(name, [np.zeros((len(d.ids), A)), np.zeros((len(d.ids), A)), rc])
        o[0][pidx[b]], o[1][pidx[b]] = P[pidx[b]], logH[pidx[b]]
    print(f"fold {k + 1} done", flush=True)


def per_item(P, logH, rc, t, lam, m):
    """Score and cost per row of mask m."""
    pick = np.argmax(P[m] - lam * np.exp(logH[m]), 1)
    j = np.arange(m.sum())
    take = has[m] & (conf[m] >= t)
    s = np.where(take, js[m], S[m][j, pick])
    c = np.where(take, jc[m], C[m][j, pick] + rc[m] + jc[m])
    return s, c


def choose(P, logH, rc, m):
    return max(((arena_s(*(lambda s, c: (s.mean(), c.mean() * 1000))(*per_item(P, logH, rc, t, l, m))), t, l)
                for t in d.THRS if t is not None for l in d.LAMS), key=lambda x: x[0])


chosen = {name: choose(*o, pool) for name, o in oof.items()}
base = "emb ridge"
sb, cb = per_item(*oof[base], *chosen[base][1:], pool)
ug = np.unique(groups[pool])
gidx = {g: np.flatnonzero(groups[pool] == g) for g in ug}
rng = np.random.default_rng(0)
draws = [np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))]) for _ in range(2000)]

fitall = pool.copy()
final = candidates(fitall)
print(f"\nCV over train + val (pooled out-of-fold), paired group bootstrap against '{base}'; held-out refitted")
for name, o in oof.items():
    s_cv, t, l = chosen[name]
    s, c = per_item(*o, t, l, pool)
    diff = np.array([arena_s(s[i].mean(), c[i].mean() * 1000) - arena_s(sb[i].mean(), cb[i].mean() * 1000)
                     for i in draws])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    hs, hc = per_item(*final[name], t, l, d.te)
    print(f"  {name:36s} CV S {s_cv:6.2f} (t {t}, lam {l:5.1f}) diff {s_cv - chosen[base][0]:+.2f} "
          f"[{lo:+.2f}, {hi:+.2f}] P(>0) {(diff > 0).mean():.2f} | held-out acc {hs.mean():.4f} "
          f"${hc.mean() * 1000:.3f}/1K S {arena_s(hs.mean(), hc.mean() * 1000):6.2f}")
