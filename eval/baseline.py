"""Stage-1 routing baseline: can a simple model predict, from the query text alone, which arm to call?

Features: embeddinggemma embeddings of the query content (context, question, options; never our answer-format line,
and never the item's source or task label, since RouterArena forbids routing by dataset). Per arm, ridge regressions
predict the graded score (in [0, 1], continuous for translation) and the log cost at RouterArena prices. The rule
picks argmax predicted score - lam * predicted cost, with lam chosen on out-of-fold predictions within the training
items (folds grouped by passage). Everything is reported on the untouched held-out items: the baseline at several
training sizes (a learning curve), each single arm, and the frontier (perfect per-item knowledge). Paired bootstrap
over held-out items gives an interval for the gain over always calling the cheapest strong arm.
"""

import argparse
import json
import os
import random

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from build_items import group_key
from frontier import arena_s, frontier
from pool_report import load
from sources import LETTERS

ALPHAS = np.logspace(-1, 3, 9)
LAMS = np.concatenate([[0.0], np.logspace(0, 6, 121)])


def query_text(it):
    parts = [it.get("context") or "", it["question"], it.get("starter_code") or ""]
    if it.get("options"):
        parts.append("\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(it["options"])))
    return "\n\n".join(p for p in parts if p)


def embed(items, ids, model_dir, cache):
    have = {}
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        have = dict(zip(z["ids"], z["emb"]))
    todo = [i for i in ids if i not in have]
    if todo:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(model_dir, device="cuda")
        m.max_seq_length = 1024
        e = m.encode([query_text(items[i]) for i in todo], prompt_name="Classification", batch_size=32,
                     show_progress_bar=False, normalize_embeddings=True)
        have.update(zip(todo, e))
        np.savez(cache, ids=np.array(list(have)), emb=np.stack(list(have.values())))
    return np.stack([have[i] for i in ids])


def fit_predict(Xtr, S, C, Xte):
    """Per arm: predicted score (clipped to [0, 1]) and predicted cost."""
    ps, pc = [], []
    for k in range(S.shape[1]):
        ps.append(np.clip(RidgeCV(alphas=ALPHAS).fit(Xtr, S[:, k]).predict(Xte), 0, 1))
        pc.append(np.exp(RidgeCV(alphas=ALPHAS).fit(Xtr, np.log(C[:, k] + 1e-9)).predict(Xte)))
    return np.stack(ps, 1), np.stack(pc, 1)


def route(ps, pc, lam):
    return np.argmax(ps - lam * pc - 1e-12 * pc, axis=1)


def realised(S, C, pick):
    i = np.arange(len(S))
    return S[i, pick].mean(), C[i, pick].mean() * 1000


def choose_lam(X, S, C, groups):
    """lam maximising S on out-of-fold predictions within the training items."""
    oof_s, oof_c = np.zeros_like(S), np.zeros_like(C)
    for tr, te in GroupKFold(5).split(X, groups=groups):
        oof_s[te], oof_c[te] = fit_predict(X[tr], S[tr], C[tr], X[te])
    return max(LAMS, key=lambda l: arena_s(*realised(S, C, route(oof_s, oof_c, l))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--embedder", default="/models/embeddinggemma-2")
    ap.add_argument("--emb-cache", default="data/emb/embeddinggemma-2.npz")
    ap.add_argument("--sizes", default="500,1000,2000,all")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.emb_cache), exist_ok=True)

    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    want = {l.strip() for l in open(a.ids) if l.strip()}
    runs = [load(r, want, items) for r in a.runs]
    ids = sorted(set.intersection(*(set(r) for r in runs)))
    names = [r.split("/")[-1] for r in a.runs]
    S = np.array([[r[i]["score"] for r in runs] for i in ids])
    C = np.array([[r[i]["routerarena_usd"] for r in runs] for i in ids])
    X = embed(items, ids, a.embedder, a.emb_cache)
    groups = np.array([group_key(items[i]) for i in ids])
    held = np.array([items[i]["split"] == "heldout" for i in ids])
    tr_idx, te_idx = np.where(~held)[0], np.where(held)[0]
    print(f"items labelled by all {len(runs)} arms: {len(ids)} ({len(tr_idx)} train, {len(te_idx)} held-out)\n")

    Ste, Cte = S[te_idx], C[te_idx]
    print("held-out, single arms")
    single = []
    for k, n in enumerate(names):
        acc, cost = realised(Ste, Cte, np.full(len(te_idx), k))
        single.append((arena_s(acc, cost), k))
        print(f"  {n:28s} score {acc:.3f}  ${cost:.3f}  S {arena_s(acc, cost):.1f}")
    base_s, base_k = max(single)
    print(f"  best single arm: {names[base_k]} (S {base_s:.1f})")
    lam, acc, cost, s = max(frontier(Ste, Cte), key=lambda r: r[3])
    print(f"  frontier (perfect per-item knowledge): score {acc:.3f}  ${cost:.3f}  S {s:.1f}\n")

    print("held-out, baseline router by training size (lam chosen out-of-fold on the training items)")
    rng = random.Random(a.seed)
    tr_groups = sorted(set(groups[tr_idx]))
    rng.shuffle(tr_groups)
    for size in a.sizes.split(","):
        if size == "all":
            sub = tr_idx
        else:
            chosen, n = set(), 0
            for g in tr_groups:
                if n >= int(size):
                    break
                chosen.add(g)
                n += int((groups[tr_idx] == g).sum())
            sub = tr_idx[np.isin(groups[tr_idx], list(chosen))]
        lam = choose_lam(X[sub], S[sub], C[sub], groups[sub])
        ps, pc = fit_predict(X[sub], S[sub], C[sub], X[te_idx])
        pick = route(ps, pc, lam)
        acc, cost = realised(Ste, Cte, pick)
        # paired bootstrap of S(router) - S(best single arm) over held-out items
        i = np.arange(len(te_idx))
        rs, bs = Ste[i, pick], Cte[i, pick]
        ss, sc = Ste[:, base_k], Cte[:, base_k]
        brng = np.random.default_rng(0)
        diffs = []
        for _ in range(1000):
            b = brng.integers(0, len(i), len(i))
            diffs.append(arena_s(rs[b].mean(), bs[b].mean() * 1000) - arena_s(ss[b].mean(), sc[b].mean() * 1000))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        share = np.bincount(pick, minlength=len(names)) / len(pick)
        print(f"  n_train {len(sub):5d}  lam {lam:8.0f}  score {acc:.3f}  ${cost:.3f}  S {arena_s(acc, cost):.1f}  "
              f"vs best single {arena_s(acc, cost) - base_s:+.1f} [95% {lo:+.1f}, {hi:+.1f}]  picks "
              + " ".join(f"{n.replace('deepseek-', 'ds-').replace('-preview', '').replace('-it', '')}={p:.0%}"
                         for n, p in zip(names, share) if p > 0))


if __name__ == "__main__":
    main()
