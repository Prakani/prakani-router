"""Prakani Router 1.0's arm choice for every query of a RouterArena split, written as a decision cache that the
RouterArena router class (router_inference/router/prakani_router.py) reads. Runs in the gpu container:

    python submit/route_arena.py --split full --out data/arena/prakani_router_decisions.jsonl

The router is the one chosen on our val split (docs/experiments.md): the mean of two per-arm P(correct) predictors
(embeddinggemma-2 ridge, d3-mini LoRA), the arm maximising mean P(correct) - LAM * predicted cost (cost
from the embedding ridge). The ridges are fitted on our train part only, as in the evaluation. The jev-first step
(lettered options, jev's top probability >= THRESHOLD) is applied by the RouterArena class; the arm here is used for
every query jev does not answer.

The query is routed exactly as RouterArena passes it (prompt_formatted, or prompt). Nothing about the query's dataset
is used, and nothing from RouterArena is stored for training: only the query's SHA-1 and our router's outputs.
"""

import argparse
import hashlib
import json
import os

import numpy as np

from baseline import fit_predict, route
from predict import ArmScorer

ROUTER = dict(data="data/router_s1h2_4arms.jsonl", emb_cache="data/emb/embeddinggemma-2.npz",
              embedder="/models/embeddinggemma-2",
              d3=[("/models/d3-mini", "runs/router-s1h2-mini")],
              lam=45.0, threshold=0.85)  # chosen on val with the router's own cost counted (eval/router_cost_select.py)


def ridges(out_dir):
    """Fit the score and cost ridges on our train part and save their weights (the release artifact)."""
    from sklearn.linear_model import RidgeCV
    rows = [json.loads(l) for l in open(ROUTER["data"]) if json.loads(l)["part"] == "train"]
    arms = list(rows[0]["scores"])
    z = np.load(ROUTER["emb_cache"], allow_pickle=True)
    cache = dict(zip(z["ids"], z["emb"]))
    X = np.stack([cache[r["id"]] for r in rows])
    S = np.array([[r["scores"][a] for a in arms] for r in rows])
    C = np.array([[r["costs"][a] for a in arms] for r in rows])
    from baseline import ALPHAS
    w = {}
    for k, a in enumerate(arms):
        s = RidgeCV(alphas=ALPHAS).fit(X, S[:, k])
        c = RidgeCV(alphas=ALPHAS).fit(X, np.log(C[:, k] + 1e-9))
        w[f"score_coef_{k}"], w[f"score_icpt_{k}"] = s.coef_, s.intercept_
        w[f"cost_coef_{k}"], w[f"cost_icpt_{k}"] = c.coef_, c.intercept_
    os.makedirs(out_dir, exist_ok=True)
    np.savez(f"{out_dir}/ridges.npz", arms=np.array(arms), **w)
    return arms, w


def apply_ridges(arms, w, X):
    ps = np.stack([np.clip(X @ w[f"score_coef_{k}"] + w[f"score_icpt_{k}"], 0, 1) for k in range(len(arms))], 1)
    pc = np.stack([np.exp(X @ w[f"cost_coef_{k}"] + w[f"cost_icpt_{k}"]) for k in range(len(arms))], 1)
    return ps, pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["sub_10", "full", "robustness"])
    ap.add_argument("--routerarena", default="/routerarena")
    ap.add_argument("--out", required=True)
    ap.add_argument("--release", default="runs/release-1.0")
    ap.add_argument("--check", action="store_true", help="also check the saved ridges against fit_predict")
    a = ap.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer

    path = {"sub_10": "router_data_10.json", "full": "router_data.json", "robustness": "router_robustness.json"}
    data = json.load(open(f"{a.routerarena}/dataset/{path[a.split]}"))
    queries = sorted({e.get("prompt_formatted") or e.get("prompt") for e in data if e.get("global index")})
    print(f"{a.split}: {len(data)} entries, {len(queries)} distinct queries", flush=True)

    arms, w = ridges(a.release)
    if a.check:  # the saved weights give the same predictions as the evaluated fit_predict
        rows = [json.loads(l) for l in open(ROUTER["data"])]
        z = np.load(ROUTER["emb_cache"], allow_pickle=True)
        cache = dict(zip(z["ids"], z["emb"]))
        tr = [r for r in rows if r["part"] == "train"]
        te = [r for r in rows if r["part"] == "heldout"][:200]
        Xtr, Xte = np.stack([cache[r["id"]] for r in tr]), np.stack([cache[r["id"]] for r in te])
        S = np.array([[r["scores"][x] for x in arms] for r in tr])
        C = np.array([[r["costs"][x] for x in arms] for r in tr])
        ps0, pc0 = fit_predict(Xtr, S, C, Xte)
        ps1, pc1 = apply_ridges(arms, w, Xte)
        print(f"ridge check: max |score diff| {np.abs(ps0 - ps1).max():.2e}, "
              f"max cost ratio {np.abs(np.log(pc0 / pc1)).max():.2e}", flush=True)

    m = SentenceTransformer(ROUTER["embedder"], device="cuda")
    m.max_seq_length = 1024
    X = m.encode(queries, prompt_name="Classification", batch_size=32, show_progress_bar=False,
                 normalize_embeddings=True)
    del m
    torch.cuda.empty_cache()
    ps_emb, pc = apply_ridges(arms, w, X)
    preds = [ps_emb]
    for base, run in ROUTER["d3"]:
        s = ArmScorer(base, run)
        assert s.arms == arms, (s.arms, arms)
        preds.append(s.predict(queries))
        print(f"scored with {run}", flush=True)
        del s
        torch.cuda.empty_cache()
    P = np.mean(preds, axis=0)
    pick = route(P, pc, ROUTER["lam"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for q, k, p, c, parts in zip(queries, pick, P, pc, zip(*preds)):
            f.write(json.dumps({"key": hashlib.sha1(q.encode()).hexdigest(), "arm": arms[k],
                                "p": dict(zip(arms, map(float, p))), "cost_hat": dict(zip(arms, map(float, c))),
                                "p_parts": [list(map(float, x)) for x in parts]}) + "\n")
    shares = np.bincount(pick, minlength=len(arms)) / len(pick)
    print("arms: " + ", ".join(f"{x} {s:.1%}" for x, s in zip(arms, shares)))
    json.dump({**ROUTER, "arms": arms}, open(f"{a.release}/router.json", "w"), indent=2)


if __name__ == "__main__":
    main()
