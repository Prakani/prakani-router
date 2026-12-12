"""Lite router: fine-tune vllm-sr/vela3.1-pico-150m's encoder (153M) with two linear heads on its mean-pooled query
embedding: P(correct) per arm (sigmoid, BCE on the graded score, soft targets as for d3) and log cost per arm (MSE).
One encoder pass per query at inference. Same data and splits as the d3 routers; the checkpoint with the lowest val
loss is kept; predictions for every item go to <out>/preds.jsonl ({"id", "p": {arm: P}, "c": {arm: cost}}).

    python train/train_vela.py --data data/router_s1h2_4arms.jsonl --out runs/router-vela-pico
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from baseline import query_text
from sources import LETTERS

# generic wrappers of our own (not RouterArena's templates), so the router does not key on prompt formatting
WRAP_PRE = ["", "Answer the following question.", "Please solve this.", "Question:", "Think carefully and answer.",
            "Help me with this:", "Task:", "Respond with the correct answer."]
WRAP_POST = ["", "Give only the final answer.", "Explain briefly.", "Be concise.", "Show your reasoning."]


def augment(it, rng):
    """One random, label-preserving rendering of an item (the models' grades stay those of the original)."""
    it = dict(it)
    opts = list(it.get("options") or [])
    if opts:
        ans = it.get("answer")
        right = LETTERS.index(ans) if isinstance(ans, str) and len(ans) == 1 and ans in LETTERS[:len(opts)] else None
        if right is not None and len(opts) > 3 and rng.random() < 0.3:  # drop one wrong option
            wrong = [k for k in range(len(opts)) if k != right]
            drop = wrong[rng.integers(len(wrong))]
            opts = [o for k, o in enumerate(opts) if k != drop]
        if rng.random() < 0.5:
            opts = [opts[k] for k in rng.permutation(len(opts))]
        it["options"] = opts
    ctx = it.get("context") or ""
    if ctx and rng.random() < 0.5:
        w = ctx.split()
        if len(w) > 60:
            n = int(len(w) * rng.uniform(0.5, 1.0))
            st = rng.integers(0, len(w) - n + 1)
            it["context"] = " ".join(w[st:st + n])
    if rng.random() < 0.5:
        for f in ("context", "question"):
            if it.get(f):
                w = it[f].split()
                keep = [x for x in w if rng.random() >= 0.1]
                it[f] = " ".join(keep or w)
    text = query_text(it)
    if rng.random() < 0.3:
        pre, post = WRAP_PRE[rng.integers(len(WRAP_PRE))], WRAP_POST[rng.integers(len(WRAP_POST))]
        text = "\n\n".join(x for x in (pre, text, post) if x)
    return text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("train")


class STEncoder(nn.Module):
    """A sentence-transformers model (e.g. embeddinggemma-2) as the encoder: pooled, normalised embedding."""

    def __init__(self, st):
        super().__init__()
        self.st = st

    def forward(self, ids, mask):
        return self.st({"input_ids": ids, "attention_mask": mask})["sentence_embedding"]


class Router(nn.Module):
    def __init__(self, encoder, n_arms, hidden=768):
        super().__init__()
        self.encoder = encoder
        self.score = nn.Linear(hidden, n_arms)
        self.cost = nn.Linear(hidden, n_arms)

    def forward(self, ids, mask):
        if isinstance(self.encoder, STEncoder):  # sentence-transformers model: its own pooled embedding
            v = self.encoder(ids, mask).float()
            return self.score(v), self.cost(v)
        h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask.unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1)
        return self.score(v), self.cost(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="/models/vela3.1-pico-150m")
    ap.add_argument("--items", default="data/items_all.jsonl")
    ap.add_argument("--epochs", type=float, default=4.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--cost-weight", type=float, default=0.1, help="weight of the log-cost MSE in the loss")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--aug", action="store_true", help="a fresh random rendering of each training item per step")
    ap.add_argument("--freeze-layers", type=int, default=0, help="freeze the embeddings and the lowest N layers")
    ap.add_argument("--st", action="store_true", help="--base is a sentence-transformers model (embeddinggemma-2)")
    ap.add_argument("--st-prompt", default="Classification", help="the model's prompt name, as at inference")
    ap.add_argument("--save-every", type=int, default=200, help="write a resumable last.pt every N steps")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.st:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(a.base, device="cuda")
        prefix = st.prompts.get(a.st_prompt, "")
        hidden = st.get_sentence_embedding_dimension()

        def tok(text, truncation=True, max_length=None):
            return st.tokenizer(prefix + text, truncation=truncation, max_length=max_length)

        encoder = STEncoder(st)
    else:
        sys.path.insert(0, a.base)
        from vela3_encoder import DecisionEncoder

        de = DecisionEncoder.load(a.base, device="cuda")
        tok, encoder, hidden = de.tok, de.encoder, 768
    rows = [json.loads(l) for l in open(a.data)]
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    arms = list(rows[0]["scores"])
    S = torch.tensor([[r["scores"][x] for x in arms] for r in rows], dtype=torch.float32)
    LC = torch.tensor(np.log(np.array([[r["costs"][x] for x in arms] for r in rows]) + 1e-9), dtype=torch.float32)
    enc = [tok(query_text(items[r["id"]]), truncation=True, max_length=a.max_len)["input_ids"] for r in rows]
    part = np.array([r["part"] for r in rows])
    idx = {p: np.where(part == p)[0] for p in ("train", "val", "heldout")}
    lc_mu, lc_sd = LC[idx["train"]].mean(0), LC[idx["train"]].std(0)
    model = Router(encoder, len(arms), hidden).cuda()
    model.cost.bias.data = lc_mu.cuda().clone()
    if a.freeze_layers:
        enc_m = model.encoder
        for n_, p_ in enc_m.named_parameters():
            if "embed" in n_ or any(f"layers.{k}." in n_ for k in range(a.freeze_layers)):
                p_.requires_grad_(False)
        log.info(f"frozen: embeddings + layers 0..{a.freeze_layers - 1}; trainable "
                 f"{sum(p_.numel() for p_ in model.parameters() if p_.requires_grad) / 1e6:.1f}M")
    if not a.st:
        del de

    def batch(ix, toks=None):
        toks = toks or [enc[i] for i in ix]
        L = max(len(t) for t in toks)
        ids = torch.zeros(len(ix), L, dtype=torch.long)
        mask = torch.zeros(len(ix), L, dtype=torch.long)
        for k, t in enumerate(toks):
            ids[k, :len(t)], mask[k, :len(t)] = torch.tensor(t), 1
        return ids.cuda(), mask.cuda()

    aug_rng = np.random.default_rng(a.seed + 1)

    def train_toks(ix):
        if not a.aug:
            return None
        return [tok(augment(items[rows[i]["id"]], aug_rng), truncation=True, max_length=a.max_len)["input_ids"]
                for i in ix]

    def loss_of(ix, zs, zc):
        ls = nn.functional.binary_cross_entropy_with_logits(zs, S[ix].cuda())
        lc = (((zc - LC[ix].cuda()) / lc_sd.cuda()) ** 2).mean()
        return ls, lc

    def run(ix_all, bs=32):
        model.eval()
        ps, cs = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            order = sorted(ix_all, key=lambda i: len(enc[i]))
            for s in range(0, len(order), bs):
                ix = order[s:s + bs]
                zs, zc = model(*batch(ix))
                ps.append((ix, zs.float(), zc.float()))
        model.train()
        ix = np.concatenate([p[0] for p in ps])
        zs, zc = torch.cat([p[1] for p in ps]), torch.cat([p[2] for p in ps])
        return ix, zs, zc

    def val_loss():
        ix, zs, zc = run(idx["val"])
        ls, lc = loss_of(ix, zs, zc)
        return ls.item(), lc.item()

    opt = torch.optim.AdamW([{"params": [p_ for p_ in model.encoder.parameters() if p_.requires_grad], "lr": a.lr},
                             {"params": list(model.score.parameters()) + list(model.cost.parameters()),
                              "lr": a.head_lr}], weight_decay=0.01)
    steps = int(a.epochs * len(idx["train"]) / a.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 50) * max(0.0, 1 - s / steps))
    rng = np.random.default_rng(a.seed)
    best, best_state, t0, step = (float("inf"), None), None, time.time(), 0

    def save_atomic(obj, path):  # a crash or a full disk mid-write never leaves a truncated checkpoint behind
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def save_last():
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                     "best": best, "rng": rng.bit_generator.state, "aug_rng": aug_rng.bit_generator.state},
                    out / "last.pt")

    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        step, best = ck["step"], tuple(ck["best"])
        rng.bit_generator.state, aug_rng.bit_generator.state = ck["rng"], ck["aug_rng"]
        if (out / "best.pt").exists():
            best_state = torch.load(out / "best.pt", map_location="cpu")
        log.info(f"resumed from step {step} (best {best[0]:.4f} at {best[1]})")
    log.info(f"train {len(idx['train'])}, val {len(idx['val'])}, held-out {len(idx['heldout'])}; arms {arms}; {steps} steps")
    while step < steps:
        perm = rng.permutation(idx["train"])
        for s in range(0, len(perm) - a.batch_size + 1, a.batch_size):
            ix = perm[s:s + a.batch_size]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zs, zc = model(*batch(ix, train_toks(ix)))
            ls, lc = loss_of(ix, zs.float(), zc.float())
            (ls + a.cost_weight * lc).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
            step += 1
            if step % a.eval_every == 0 or step == steps:
                vs, vc = val_loss()
                if vs < best[0]:
                    best = (vs, step)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    save_atomic(best_state, out / "best.pt")
                log.info(f"step {step}/{steps} val score-loss {vs:.4f} cost-mse {vc:.3f} (best {best[0]:.4f} at {best[1]})")
            if step % a.save_every == 0:
                save_last()
            if step >= steps:
                break
    model.load_state_dict(best_state)
    ix, zs, zc = run(np.arange(len(rows)))
    P, C = torch.sigmoid(zs).cpu().numpy(), np.exp(zc.cpu().numpy())
    with open(out / "preds.jsonl", "w") as fh:
        for k, i in enumerate(ix):
            fh.write(json.dumps({"id": rows[i]["id"], "p": dict(zip(arms, map(float, P[k]))),
                                 "c": dict(zip(arms, map(float, C[k])))}) + "\n")
    json.dump({**vars(a), "arms": arms, "best": {"val_score_loss": best[0], "step": best[1]},
               "minutes": round((time.time() - t0) / 60, 1)}, open(out / "train-summary.json", "w"), indent=1)
    log.info(f"best val score-loss {best[0]:.4f} at step {best[1]}; wrote {out}/preds.jsonl")


if __name__ == "__main__":
    main()
