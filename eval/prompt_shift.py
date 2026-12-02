"""Does the chosen router hold up when the query carries answer-format instructions? Training text is the query
content only (baseline.query_text); a benchmark harness sends the query wrapped in its own instructions. We test this
with OUR OWN answer prompts (callers/prompts.render), never RouterArena's templates.

    python eval/prompt_shift.py --data data/router_s1h2_4arms.jsonl --runs mini=runs/router-s1h2-mini \
        flash=runs/router-s1h2-flash --t 0.85 --lam 50

Reports: (1) parity, our ArmScorer on content-only text against the training run's preds.jsonl; (2) held-out S of the
fixed policy (t, lam chosen earlier on val) with content-only text and with rendered prompts, for every router and
the mean; (3) how often the arm changes.
"""

import argparse
import json

import numpy as np

from baseline import fit_predict, query_text, route
from frontier import arena_s
from full_cascade import JEV
from predict import ArmScorer
from prompts import render

BASES = {"mini": "/models/d3-mini", "flash": "/models/d3-flash"}


def embed_texts(texts, model_dir="/models/embeddinggemma-2"):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_dir, device="cuda")
    m.max_seq_length = 1024
    e = m.encode(texts, prompt_name="Classification", batch_size=32, show_progress_bar=False,
                 normalize_embeddings=True)
    del m
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir, name in " + ",".join(BASES))
    ap.add_argument("--items", default="data/items_all.jsonl")
    ap.add_argument("--emb-cache", default="data/emb/embeddinggemma-2.npz")
    ap.add_argument("--t", type=float, required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--out", default="runs/prompt_shift.json")
    a = ap.parse_args()
    import torch

    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    hard_src = {json.loads(l)["source"] for l in open("data/items_hard.jsonl")}
    jev = {r["id"]: r for r in map(json.loads, open(JEV)) if r.get("ok")}
    rows = [json.loads(l) for l in open(a.data)]
    arms = list(rows[0]["scores"])
    tr = [r for r in rows if r["part"] == "train"]
    te = [r for r in rows if r["part"] == "heldout"]
    S = np.array([[r["scores"][x] for x in arms] for r in te])
    C = np.array([[r["costs"][x] for x in arms] for r in te])
    ids = [r["id"] for r in te]
    texts = {"content": [query_text(items[i]) for i in ids], "rendered": [render(items[i]) for i in ids]}
    mc = np.array([items[i]["task"] == "mcq" and i in jev for i in ids])
    conf = np.array([max(jev[i]["probabilities"].values()) if m else 0.0 for i, m in zip(ids, mc)])
    js = np.array([jev[i]["score"] if m else 0.0 for i, m in zip(ids, mc)])
    jc = np.array([jev[i]["routerarena_usd"] if m else 0.0 for i, m in zip(ids, mc)])
    hard = np.array([items[i]["source"] in hard_src for i in ids])

    z = np.load(a.emb_cache, allow_pickle=True)
    cache = dict(zip(z["ids"], z["emb"]))
    Xtr = np.stack([cache[r["id"]] for r in tr])
    Str = np.array([[r["scores"][x] for x in arms] for r in tr])
    Ctr = np.array([[r["costs"][x] for x in arms] for r in tr])

    scores, costs, report = {}, {}, {}
    for kind, tx in texts.items():
        X = embed_texts(tx)
        if kind == "content":
            X0 = np.stack([cache[i] for i in ids])
            report["embedding parity (max |diff|)"] = float(np.abs(X - X0).max())
        ps, pc = fit_predict(Xtr, Str, Ctr, X)
        scores[("embedding", kind)], costs[kind] = ps, pc
    torch.cuda.empty_cache()
    for spec in a.runs:
        name, run = spec.split("=")
        scorer = ArmScorer(BASES[name], run)
        assert scorer.arms == arms, scorer.arms
        for kind, tx in texts.items():
            scores[(name, kind)] = scorer.predict(tx)
        ref = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(f"{run}/preds.jsonl")}
        P0 = np.array([[ref[i][x] for x in arms] for i in ids])
        report[f"{name} parity (max |diff|)"] = float(np.abs(scores[(name, "content")] - P0).max())
        del scorer
        torch.cuda.empty_cache()
    names = ["embedding"] + [s.split("=")[0] for s in a.runs]
    for kind in texts:
        scores[("mean", kind)] = np.mean([scores[(n, kind)] for n in names], axis=0)

    def outcome(m, pick):
        j = np.arange(m.sum())
        s, c = S[m][j, pick], C[m][j, pick]
        take = mc[m] & (conf[m] >= a.t)
        s = np.where(take, js[m], s)
        c = np.where(take, jc[m], c + np.where(mc[m], jc[m], 0))
        return s.mean(), c.mean() * 1000

    for n in names + ["mean"]:
        picks = {}
        for kind in texts:
            pick = route(scores[(n, kind)], costs[kind], a.lam)
            picks[kind] = pick
            cols = []
            for lab, m in (("all", np.ones(len(ids), bool)), ("first", ~hard), ("hard", hard)):
                acc, cost = outcome(m, pick[m])
                cols.append(f"{acc:.3f} {cost:6.3f} {arena_s(acc, cost):5.1f}")
            line = " | ".join(cols)
            report[f"{n} {kind}"] = line
            print(f"{n:10s} {kind:9s} {line}", flush=True)
        changed = float((picks["content"] != picks["rendered"]).mean())
        report[f"{n} arm changed"] = changed
        print(f"{n:10s} arm changed on {changed:.1%} of held-out items", flush=True)
    for k, v in report.items():
        if "parity" in k:
            print(k, v)
    json.dump(report, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
