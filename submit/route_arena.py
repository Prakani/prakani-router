"""Prakani Router 1.2's arm choice for every query of a RouterArena split, written as a decision cache that the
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

VERSIONS = {
    # 1.2: lam re-chosen on val at the 2026-12-08 prices (eval/reprice_check.py)
    "1.2": dict(data="data/router_s1h2_4arms.jsonl", emb_cache="data/emb/embeddinggemma-2.npz",
                embedder="/models/embeddinggemma-2", d3=[("/models/d3-mini", "runs/router-s1h2-mini")],
                fit_parts=["train"], pplx=False, lam=50.1, threshold=0.60),
    # 1.3 candidate (docs/experiments.md 2026-12-12): ridges on [embedding, 3 x pplx-decider probabilities], code items
    # in the data, fitted on train + val, no d3-mini; t and lam chosen by cross-validation (eval/cv_select.py)
    "1.3": dict(data="data/router_s1h2c_4arms.jsonl", emb_cache="data/emb/embeddinggemma-2.npz",
                embedder="/models/embeddinggemma-2", d3=[], fit_parts=["train", "val"], pplx=True,
                pplx_items="data/pool/perplexity__pplx-decider-v1.3:free__features.jsonl",
                pplx_arena="data/arena/pplx_features.jsonl", pplx_scale=3.0, lam=70.8, threshold=0.65),
}
ROUTER = VERSIONS["1.2"]


def pplx_matrix(path, keys):
    """The pplx-decider question probabilities, in decider_features.QUESTIONS order, for each key."""
    from decider_features import QUESTIONS
    rows = {x["id"]: x for x in map(json.loads, open(path)) if x.get("ok")}
    missing = [k for k in keys if k not in rows]
    assert not missing, f"{len(missing)} keys without pplx features in {path}, e.g. {missing[:3]}"
    cols = [(q, c) for q, spec in QUESTIONS.items() for c in spec["criteria"]]
    return np.array([[rows[k]["probabilities"][q].get(c, 0.0) for q, c in cols] for k in keys])


def features(X, keys, source):
    """The ridge input: the embedding, plus the scaled pplx features for versions that use them."""
    if not ROUTER.get("pplx"):
        return X
    return np.c_[X, ROUTER["pplx_scale"] * pplx_matrix(ROUTER[source], keys)]


# labelled answers of the 4 arms (token counts), for re-pricing the train costs at a newer price table
POOL = {"deepseek/deepseek-v4-flash": "data/pool/deepseek__deepseek-v4-flash__cheapest.jsonl",
        "google/gemma-4-31b-it": "data/pool/google__gemma-4-31b-it__kt.jsonl",
        "deepseek/deepseek-v4.1-flash": "data/pool/deepseek__deepseek-v4.1-flash__cheapest.jsonl",
        "google/gemini-3.8-flash": "data/pool/google__gemini-3.8-flash__google-ai-studio-flex.jsonl"}


def repriced(rows, arms, prices_path):
    """Train costs recomputed from each arm's labelled token counts at the given RouterArena price table."""
    prices = json.load(open(prices_path))
    C = np.zeros((len(rows), len(arms)))
    for k, a in enumerate(arms):
        toks = {r["id"]: r for r in map(json.loads, open(POOL[a])) if r.get("ok")}
        p = prices[a]
        C[:, k] = [(toks[r["id"]]["input_tokens"] * p["input_token_price_per_million"]
                    + toks[r["id"]]["output_tokens"] * p["output_token_price_per_million"]) / 1e6 for r in rows]
    return C


def ridges(out_dir, prices_path=None):
    """Fit the score and cost ridges on our train part and save their weights (the release artifact)."""
    from sklearn.linear_model import RidgeCV
    rows = [json.loads(l) for l in open(ROUTER["data"]) if json.loads(l)["part"] in ROUTER["fit_parts"]]
    arms = list(rows[0]["scores"])
    z = np.load(ROUTER["emb_cache"], allow_pickle=True)
    cache = dict(zip(z["ids"], z["emb"]))
    X = features(np.stack([cache[r["id"]] for r in rows]), [r["id"] for r in rows], "pplx_items")
    print(f"ridges fitted on {len(rows)} rows ({'+'.join(ROUTER['fit_parts'])}), {X.shape[1]} inputs", flush=True)
    S = np.array([[r["scores"][a] for a in arms] for r in rows])
    C = repriced(rows, arms, prices_path) if prices_path else np.array([[r["costs"][a] for a in arms] for r in rows])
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
    ap.add_argument("--version", default="1.2", choices=list(VERSIONS))
    ap.add_argument("--release", help="default runs/release-<version>")
    ap.add_argument("--prices", default="data/prices/model_cost_2026-12-08.json",
                    help="RouterArena price table for the cost ridges (1.2: 2026-12-08); '' = stored costs")
    ap.add_argument("--check", action="store_true", help="also check the saved ridges against fit_predict")
    a = ap.parse_args()
    global ROUTER
    ROUTER = VERSIONS[a.version]
    a.release = a.release or f"runs/release-{a.version}"
    import torch
    from sentence_transformers import SentenceTransformer

    path = {"sub_10": "router_data_10.json", "full": "router_data.json", "robustness": "router_robustness.json"}
    data = json.load(open(f"{a.routerarena}/dataset/{path[a.split]}"))
    queries = sorted({e.get("prompt_formatted") or e.get("prompt") for e in data if e.get("global index")})
    print(f"{a.split}: {len(data)} entries, {len(queries)} distinct queries", flush=True)

    arms, w = ridges(a.release, a.prices or None)
    if a.check:  # the saved weights give the same predictions as the evaluated fit_predict
        rows = [json.loads(l) for l in open(ROUTER["data"])]
        z = np.load(ROUTER["emb_cache"], allow_pickle=True)
        cache = dict(zip(z["ids"], z["emb"]))
        tr = [r for r in rows if r["part"] in ROUTER["fit_parts"]]
        te = [r for r in rows if r["part"] == "heldout"][:200]
        Xtr = features(np.stack([cache[r["id"]] for r in tr]), [r["id"] for r in tr], "pplx_items")
        Xte = features(np.stack([cache[r["id"]] for r in te]), [r["id"] for r in te], "pplx_items")
        S = np.array([[r["scores"][x] for x in arms] for r in tr])
        C = repriced(tr, arms, a.prices) if a.prices else np.array([[r["costs"][x] for x in arms] for r in tr])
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
    keys = [hashlib.sha1(q.encode()).hexdigest() for q in queries]
    ps_emb, pc = apply_ridges(arms, w, features(X, keys, "pplx_arena"))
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
    json.dump({**ROUTER, "version": a.version, "arms": arms, "prices": a.prices}, open(f"{a.release}/router.json", "w"),
              indent=2)


if __name__ == "__main__":
    main()
