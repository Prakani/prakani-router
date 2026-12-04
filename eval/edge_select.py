"""Lite router: the d3-edge LoRA alone (vllm-sr/d3-edge, 0.59B) on CPU, no embedding model and no Decisions-API
call. P(correct) per arm from d3-edge; predicted cost per arm from a ridge on query-length features (log characters,
log words, lettered options, digits share), fitted on train. Router cost: d3-edge's calls (one per arm, same tokenizer
as d3-mini) priced by RouterArena's local-model rule at 0.59B.

Compared on our held-out split, cost weight chosen on val, with 1.1 (emb + d3-mini + jev~~d1.3) and the other
references. No API calls.

    python eval/edge_select.py --edge runs/router-s1h2-edge/preds.jsonl
"""
import argparse
import json
import re
import sys

import numpy as np
from sklearn.linear_model import RidgeCV

ap = argparse.ArgumentParser()
ap.add_argument("--edge", default="runs/router-s1h2-edge/preds.jsonl")
ap.add_argument("--size-b", type=float, default=0.59)
args = ap.parse_args()
sys.argv = [sys.argv[0], "--models", "liquid/d1.3-ultra"]
import decision_select as d  # noqa: E402
from baseline import route  # noqa: E402
from frontier import arena_s  # noqa: E402

OPT = re.compile(r"^\s*\(?[A-J][\).:]\s", re.M)


def feats(t):
    return [np.log1p(len(t)), np.log1p(len(t.split())), float(len(OPT.findall(t)) >= 2),
            sum(c.isdigit() for c in t) / max(len(t), 1), t.count("$") / max(len(t), 1) * 100]


rows = [json.loads(l) for l in open(d.a.data)]
F = np.array([feats(r["text"]) for r in rows])
tr = d.tr
cost_len = np.stack([np.exp(RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(F[tr], np.log(d.C[tr, k] + 1e-9)).predict(F))
                     for k in range(len(d.arms))], 1)
from scipy.sparse import hstack  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

texts = [r["text"] for r in rows]
vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True).fit([t for t, m in zip(texts, tr) if m])
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=50000, sublinear_tf=True).fit(
    [t for t, m in zip(texts, tr) if m])
T = hstack([vw.transform(texts), vc.transform(texts), F]).tocsr()


def tfidf_cost():
    """alpha per arm chosen on val (log-cost MSE)."""
    out = []
    for k in range(len(d.arms)):
        y = np.log(d.C[:, k] + 1e-9)
        fits = [Ridge(alpha=a).fit(T[tr], y[tr]) for a in (0.3, 1, 3, 10)]
        best = min(fits, key=lambda m: np.mean((m.predict(T[d.va]) - y[d.va]) ** 2))
        out.append(np.exp(best.predict(T)))
    return np.stack(out, 1)


cost_tfidf = tfidf_cost()
pe = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(args.edge)}
P_edge = np.array([[pe[i][x] if i in pe else np.nan for x in d.arms] for i in d.ids])
pi, po = d.price(args.size_b)
rc_edge = np.array([sum(d.tok[i]["d3-mini"][x] * pi + po for x in d.arms) / 1e6 if e else 0.0
                    for i, e in zip(d.ids, d.va | d.te)])
none = (np.zeros(len(d.ids), bool), np.zeros(len(d.ids)), np.zeros(len(d.ids)), np.zeros(len(d.ids)))
jev = d.step1("jev-1.14~~d1.3-ultra")
from jev_answer import out_path  # noqa: E402
d.dec["d3-edge"] = d.load(out_path("vllm-sr/d3-edge"))
edge_mc = d.step1("d3-edge")  # d3-edge zero-shot (LoRA off) picks the option; local, priced at 0.59B
for n in ("jev-1.14", "d1.3-ultra", "d3-edge"):
    has, conf, sc, _ = d.step1(n)
    for part, m in (("val", d.va), ("held-out", d.te)):
        k = has & m
        print(f"  step 1 alone {n:12s} {part:8s} MC items {int(k.sum())}: acc {sc[k].mean():.3f}; "
              + ", ".join(f"conf>={t}: takes {(conf[k] >= t).mean():.0%} acc {sc[k][conf[k] >= t].mean():.3f}"
                          for t in (0.6, 0.8, 0.9)))
P_mini = d.P
p3 = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(d.a.preds)}
P_mini_only = np.array([[p3[i][x] if i in p3 else np.nan for x in d.arms] for i in d.ids])
rc_11 = d.rc
mi, mo = d.price(d.SIZE_B["d3-mini"])
rc_mini = np.array([sum(d.tok[i]["d3-mini"][x] * mi + mo for x in d.arms) / 1e6 if e else 0.0
                    for i, e in zip(d.ids, d.va | d.te)])

from baseline import embed, fit_predict  # noqa: E402

vp_in, _ = d.price(0.15)  # vela3.1-pico-150m, local rule; token count approximated by embeddinggemma's
rc_vela = np.array([d.tok[i]["embeddinggemma-2"] * vp_in / 1e6 if e else 0.0 for i, e in zip(d.ids, d.va | d.te)])
eg_in, _ = d.price(d.SIZE_B["embeddinggemma-2"])
rc_emb = np.array([d.tok[i]["embeddinggemma-2"] * eg_in / 1e6 if e else 0.0 for i, e in zip(d.ids, d.va | d.te)])
vela = {}
for pool in ("mean", "first"):
    Xv = embed(None, d.ids, None, f"data/emb/vela3.1-pico-150m-{pool}.npz")
    vela[pool] = fit_predict(Xv[d.tr], d.S[d.tr], d.C[d.tr], Xv)
vf = {json.loads(l)["id"]: json.loads(l) for l in open("runs/router-vela-pico/preds.jsonl")}
P_vft = np.array([[vf[i]["p"][x] for x in d.arms] for i in d.ids])
C_vft = np.array([[vf[i]["c"][x] for x in d.arms] for i in d.ids])
print(f"held-out {int(d.te.sum())} items ({int((d.te & d.hard).sum())} hard); lam (and threshold) chosen on val")
for name, P, H, rc, src in (
        ("1.1: emb + d3-mini + jev~~d1.3 (API)", P_mini, d.cost_hat, rc_11, jev),
        ("emb + d3-mini, no decision API", P_mini, d.cost_hat, rc_11, none),
        ("d3-mini alone, length cost", P_mini_only, cost_len, rc_mini, none),
        ("LITE: d3-edge alone, length cost", P_edge, cost_len, rc_edge, none),
        ("LITE: d3-edge, tfidf cost", P_edge, cost_tfidf, rc_edge, none),
        ("LITE+MC: d3-edge step 1 + d3-edge, tfidf cost", P_edge, cost_tfidf, rc_edge, edge_mc),
        ("LITE+MC: d3-edge step 1 + d3-edge, length cost", P_edge, cost_len, rc_edge, edge_mc),
        ("embeddinggemma ridge alone (0.74B)", d.base_s, d.cost_hat, rc_emb, none),
        ("VELA: pico-150m mean-pool ridge", vela["mean"][0], vela["mean"][1], rc_vela, none),
        ("VELA: pico-150m first-token ridge", vela["first"][0], vela["first"][1], rc_vela, none),
        ("VELA-FT: fine-tuned pico, own cost head", P_vft, C_vft, rc_vela, none),
        ("VELA-FT: fine-tuned pico, ridge cost", P_vft, vela["mean"][1], rc_vela, none),
        ("VELA-FT + frozen-vela ridge P, own cost", (P_vft + vela["mean"][0]) / 2, C_vft, rc_vela, none),
        ("VELA-FT + jev~~d1.3 step 1 (API)", P_vft, C_vft, rc_vela + 0, jev),
        ("VELA mean + d3-edge P, vela cost", (vela["mean"][0] + P_edge) / 2, vela["mean"][1], rc_vela + rc_edge, none),
        ("d3-edge, emb cost ridge", P_edge, d.cost_hat, rc_edge, none),
        ("d3-edge + emb ridge", (P_edge + d.base_s) / 2, d.cost_hat, rc_edge, none)):
    saved = d.cost_hat
    d.P, d.cost_hat, d.rc = P, H, rc
    thrs = [t for t in d.THRS if t is not None] if src[0].any() else [1.01]
    s, t, l = max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in thrs for l in d.LAMS),
                  key=lambda x: x[0])
    acc, cost, _ = d.outcome(d.te, t, l, src)
    ah, ch, _ = d.outcome(d.te & d.hard, t, l, src)
    pick = route(P[d.te], H[d.te], l)
    shares = " ".join(f"{a.split('/')[-1][:12]} {np.mean(pick == k):.0%}" for k, a in enumerate(d.arms))
    print(f"  {name:48s} val S {s:.2f} t {t} lam {l:7.1f} | held-out acc {acc:.4f} ${cost:.3f}/1K S {arena_s(acc, cost):.2f}"
          f" | hard acc {ah:.3f} | {shares}")
    d.cost_hat = saved
