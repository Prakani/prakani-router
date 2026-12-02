"""Does an answer checker find v4.1-flash's wrong answers better than guessing difficulty from the question alone?

    python eval/verifier_test.py --preds runs/verifier-v1/preds.jsonl --data data/verifier_v1.jsonl \
        --pre runs/router-s1-4arms/preds.jsonl

Held-out items only (never trained on or used for selection). The checker scores v4.1-flash's own answer; the
question-only d3 router (train_router.py, 4 arms) predicts v4.1-flash's score before it answers. For an escalation
share q, the lowest-ranked q of the items get a stronger arm's answer (already in the pool caches) instead of
v4.1-flash's. Rankings compared: checker, question-only router, random (expected value), oracle (perfect knowledge
of which v4.1 answers are wrong and the strong arm right). AUC: v4.1 answer correct (score >= 0.5) vs ranking, on
non-translation items. Gains vs random and vs the question-only router get a paired bootstrap 95% interval.
"""

import argparse
import json
from collections import defaultdict

import numpy as np

V41 = "deepseek/deepseek-v4.1-flash"
STRONG = ["z-ai/glm-5.3-flash", "google/gemma-4-31b-it"]
OPEN = {"math", "short", "chess", "translate", "code"}


def auc(score, correct):
    """P(a correct answer ranks above a wrong one), ties half (Mann-Whitney)."""
    pos, neg = score[correct], score[~correct]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = np.empty(len(allv))
    order = allv.argsort(kind="mergesort")
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):  # average ranks for ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def escalate(rank, base, strong, q):
    """Accuracy when the lowest-ranked share q (by rank; lower = more likely wrong) takes the strong answer."""
    k = int(round(q * len(base)))
    esc = np.zeros(len(base), bool)
    esc[np.argsort(rank, kind="mergesort")[:k]] = True
    return np.where(esc, strong, base).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pre", required=True, help="question-only router preds (train_router.py)")
    a = ap.parse_args()
    score, task = defaultdict(dict), {}
    for l in open(a.data):
        r = json.loads(l)
        if r["part"] == "heldout":
            score[r["item"]][r["arm"]] = r["scores"]["answer"]
            task[r["item"]] = r["task"]
    chk = {}
    for l in open(a.preds):
        r = json.loads(l)
        item, arm = r["id"].split("|", 1)
        if r["part"] == "heldout" and arm == V41:
            chk[item] = r["p"]["answer"]
    pre = {json.loads(l)["id"]: json.loads(l)["p"][V41] for l in open(a.pre) if json.loads(l)["part"] == "heldout"}
    ids = sorted(i for i in chk if i in pre and all(s in score[i] for s in STRONG + [V41]))
    print(f"held-out items with a checker score, a question-only prediction and all answers: {len(ids)} "
          f"(checker scored {len(chk)} v4.1 answers)")
    rng = np.random.default_rng(0)
    for name, sel in (("all tasks", ids), ("open answers", [i for i in ids if task[i] in OPEN]),
                      ("multiple choice / label", [i for i in ids if task[i] not in OPEN])):
        if not sel:
            continue
        base = np.array([score[i][V41] for i in sel])
        c, p = np.array([chk[i] for i in sel]), np.array([pre[i] for i in sel])
        nt = np.array([task[i] != "translate" for i in sel])
        corr = base >= 0.5
        print(f"\n== {name}: {len(sel)} items, v4.1-flash acc {base.mean():.3f}")
        print(f"   AUC (finding wrong v4.1 answers, non-translation): checker {auc(c[nt], corr[nt]):.3f}, "
              f"question-only {auc(p[nt], corr[nt]):.3f}")
        for s in STRONG:
            st = np.array([score[i][s] for i in sel])
            print(f"   escalate to {s.split('/')[-1]} (acc alone {st.mean():.3f}):")
            for q in (0.1, 0.2, 0.3):
                orc = base + 0  # oracle: escalate where strong beats base, best first, up to the share
                gain = st - base
                k = int(round(q * len(base)))
                top = np.argsort(-gain, kind="mergesort")[:k]
                orc[top] = np.maximum(base[top], st[top])
                rand = base.mean() + q * (st.mean() - base.mean())
                ac, ap_ = escalate(c, base, st, q), escalate(p, base, st, q)
                boots = rng.integers(0, len(sel), (2000, len(sel)))
                d_r = [escalate(c[b], base[b], st[b], q) - (base[b].mean() + q * (st[b].mean() - base[b].mean()))
                       for b in boots]
                d_p = [escalate(c[b], base[b], st[b], q) - escalate(p[b], base[b], st[b], q) for b in boots]
                lr, hr = np.percentile(d_r, [2.5, 97.5])
                lp, hp = np.percentile(d_p, [2.5, 97.5])
                print(f"     q {q:.0%}: checker {ac:.3f}  question-only {ap_:.3f}  random {rand:.3f}  "
                      f"oracle {orc.mean():.3f} | checker-random {ac - rand:+.3f} [{lr:+.3f}, {hr:+.3f}]  "
                      f"checker-question {ac - ap_:+.3f} [{lp:+.3f}, {hp:+.3f}]")


if __name__ == "__main__":
    main()
