"""LoRA fine-tune of d3-mini as a router: for each pool arm, one yes/no (noul) question "will this model answer the
query correctly?", trained with a soft target P(true) = the arm's graded score (continuous for translation).

    python train/train_router.py --data data/router_stage1.jsonl --out runs/router-s1

Uses the same forward pass as d3 inference (noncausal prompt
encoder, last-position hidden state times the 255-way readout, softmax over the question's option codes), checked
against d3's own logits before any update; LoRA on every projection of the text backbone, plus the readout.

Rows (build/router_data.py): {id, part: train|val|heldout, text, scores: {arm: score}, costs}. The checkpoint with the
lowest mean soft cross-entropy on "val" is kept; its probabilities for every val and held-out row go to
<out>/preds.jsonl, for eval/router_eval.py. Held-out rows are never trained on or used to select anything.
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

log = logging.getLogger("train-router")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                "gate_proj", "up_proj", "down_proj"]


def arm_questions(arms, instruction=None):
    """One noul question per arm. The key is the position; the instruction names the model, or is --instruction
    (one fixed question, e.g. for the answer checker, whose rows hold a query plus a proposed answer)."""
    if instruction:
        return {f"m{k}": {"type": "noul", "instructions": instruction,
                          "criteria": {"true": "The answer is correct", "false": "The answer is incorrect"}}
                for k in range(len(arms))}
    return {f"m{k}": {"type": "noul",
                      "instructions": f"Will the language model {arm.split('/')[-1]} answer this query correctly?",
                      "criteria": {"true": "It answers correctly", "false": "It answers incorrectly"}}
            for k, arm in enumerate(arms)}


def encode(d3, rows, arms, max_tokens, instruction=None):
    tok, qs, out, cut = d3.tokenizer, arm_questions(arms, instruction), [], 0
    for r in rows:
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        text = r["text"]
        if len(ids) > max_tokens:  # keep the end when the row ends with an answer (the final answer is there)
            text, cut = tok.decode(ids[-max_tokens:] if instruction else ids[:max_tokens]), cut + 1
        prep = d3.prepare(text, qs)
        if prep.errors:
            raise SystemExit(f"d3 rejected a prompt: {prep.errors}")
        keys = prep.questions["m0"].keys
        assert keys == ["false", "true"], keys
        out.append({"id": r["id"], "seqs": [prep.sequences[f"m{k}"] for k in range(len(arms))],
                    "y": [float(r["scores"][a]) for a in arms]})
    return out, cut


def batches(examples, size, rng, shuffle=True):
    idx = list(range(len(examples)))
    if shuffle:
        rng.shuffle(idx)
    window = size * 32
    for w in range(0, len(idx), window):
        chunk = sorted(idx[w:w + window], key=lambda i: len(examples[i]["seqs"][0]))
        groups = [chunk[i:i + size] for i in range(0, len(chunk), size)]
        if shuffle:
            rng.shuffle(groups)
        yield from groups


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="/models/d3-mini")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=8, help="items per step (each gives one sequence per arm)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--readout-lr", type=float, default=1e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--instruction", help="one fixed noul question for every row (answer checker)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.environ["D3_FAST"] = "0"

    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint

    sys.path.insert(0, args.base)
    from d3_runtime import D3, MAX_OPTIONS, sdpa_backends

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.data)]
    arms = list(rows[0]["scores"])
    d3 = D3.from_pretrained(args.base, device="cuda:0", verify="fast")
    dev = d3.device
    parts = {p: [r for r in rows if r["part"] == p] for p in ("train", "val", "heldout")}
    t0 = time.time()
    enc = {}
    for p, rs in parts.items():
        enc[p], cut = encode(d3, rs, arms, args.max_tokens, args.instruction)
        log.info(f"{p}: {len(rs)} items x {len(arms)} arms, {cut} truncated to {args.max_tokens} tokens")
    log.info(f"encoded in {time.time() - t0:.0f}s; arms {arms}")
    train, val = enc["train"], enc["val"]

    lm = d3.backbone.language_model
    d3.backbone.requires_grad_(False)
    peft_lm = get_peft_model(lm, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                            target_modules=LORA_TARGETS, bias="none"))
    readout = torch.nn.Parameter(d3.readout.detach().clone().float())
    lora_params = [p for p in peft_lm.parameters() if p.requires_grad]
    embed = d3.backbone.get_input_embeddings()

    def last_hidden(seqs):
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), d3.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, width - len(s):] = torch.as_tensor(s)
            mask[i, width - len(s):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        e = d3.encoder
        hidden = embed(ids)
        ramp = torch.arange(width, device=dev).view(1, 1, -1).expand(4, len(seqs), -1)
        text_positions, mrope = ramp[0], ramp[1:]
        rope = lm.rotary_emb(hidden, mrope)
        keys = mask.bool()[:, None, None, :]
        scan = e.recurrent_mask(config=lm.config, inputs_embeds=hidden, attention_mask=mask,
                                past_key_values=None, position_ids=text_positions)
        for layer, softmax in e.stack:
            kw = dict(position_embeddings=rope, attention_mask=keys if softmax else scan,
                      position_ids=text_positions, past_key_values=None, use_cache=False)
            if torch.is_grad_enabled():
                hidden = checkpoint(layer, hidden, use_reentrant=False, **kw)
            else:
                hidden = layer(hidden, **kw)
        return lm.norm(hidden)[:, -1]

    def logits(seqs, counts):
        z = last_hidden(seqs).float() @ readout.T
        invalid = torch.arange(MAX_OPTIONS, device=dev)[None] >= torch.as_tensor(counts, device=dev)[:, None]
        return z.masked_fill(invalid, float("-inf")) / d3.temperature

    def batch_loss(batch):
        """Mean soft cross-entropy over items x arms; also P(true) per item and arm."""
        seqs = [s for e in batch for s in e["seqs"]]
        z = logits(seqs, [2] * len(seqs))[:, :2]
        y = torch.as_tensor([v for e in batch for v in e["y"]], device=dev)
        logp = torch.log_softmax(z, -1)
        loss = -(y * logp[:, 1] + (1 - y) * logp[:, 0])
        return loss.mean(), logp[:, 1].exp().view(len(batch), -1)

    def predict(examples):
        peft_lm.eval()
        probs, total = [None] * len(examples), 0.0
        with torch.no_grad(), sdpa_backends(dev):
            for b in batches(examples, max(1, args.batch_size // args.grad_accum), rng, shuffle=False):
                l, p = batch_loss([examples[i] for i in b])
                total += l.item() * len(b)
                for i, row in zip(b, p.tolist()):
                    probs[i] = row
        peft_lm.train()
        return total / len(examples), probs

    # parity: before any update, our forward pass must give d3's own inference probabilities
    with torch.no_grad(), sdpa_backends(dev):
        seqs = [s for e in val[:2] for s in e["seqs"][:2]]
        ours = torch.softmax(logits(seqs, [2] * len(seqs)), -1)
        theirs = torch.softmax(d3.logits(seqs, [2] * len(seqs)) / d3.temperature, -1)
        gap = (ours - theirs).abs().max().item()
    if gap > 0.02:
        raise SystemExit(f"training forward differs from d3 inference by {gap:.4f}")
    log.info(f"parity with d3 inference OK (max probability gap {gap:.5f})")

    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr},
                             {"params": [readout], "lr": args.readout_lr}], weight_decay=0.0)
    total = args.max_steps or math.ceil(len(train) / args.batch_size * args.epochs)
    warmup = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    order, r = [], random.Random(args.seed)
    while len(order) < total:
        order += list(batches(train, args.batch_size, r))
    order = order[:total]

    l0, _ = predict(val)
    log.info(f"step 0 val loss {l0:.4f}")
    best, best_state, history = (l0, 0), None, [{"step": 0, "val_loss": l0}]
    micro = math.ceil(args.batch_size / args.grad_accum)
    started = time.time()
    peft_lm.train()
    for step in range(1, total + 1):
        b = order[step - 1]
        for j in range(0, len(b), micro):
            part = [train[i] for i in b[j:j + micro]]
            with sdpa_backends(dev):
                loss, _ = batch_loss(part)
                (loss * len(part) / len(b)).backward()
        torch.nn.utils.clip_grad_norm_(lora_params + [readout], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0:
            rate = step * args.batch_size / (time.time() - started)
            log.info(f"step {step}/{total} loss {loss.item():.4f} {rate:.1f} items/s, "
                     f"eta {(total - step) * args.batch_size / rate / 60:.0f} min")
        if step % args.eval_every == 0 or step == total:
            lv, _ = predict(val)
            history.append({"step": step, "val_loss": lv})
            log.info(f"step {step} val loss {lv:.4f} (best {best[0]:.4f} at {best[1]})")
            if lv < best[0]:
                best = (lv, step)
                best_state = ({k: v.detach().cpu().clone() for k, v in peft_lm.state_dict().items() if "lora_" in k},
                              readout.detach().cpu().clone())

    if best_state is not None:
        peft_lm.load_state_dict(best_state[0], strict=False)
        readout.data.copy_(best_state[1].to(dev))
    with open(out / "preds.jsonl", "w") as f:
        for p in ("val", "heldout"):
            _, probs = predict(enc[p])
            for e, pr in zip(enc[p], probs):
                f.write(json.dumps({"id": e["id"], "part": p, "p": dict(zip(arms, pr))}) + "\n")
    (out / "train-summary.json").write_text(json.dumps(
        {**vars(args), "arms": arms, "n": {p: len(v) for p, v in enc.items()}, "best": {"val_loss": best[0],
         "step": best[1]}, "history": history, "minutes": round((time.time() - started) / 60, 1)}, indent=2))
    if best_state is not None:
        torch.save({"lora": best_state[0], "readout": best_state[1]}, out / "best_adapter.pt")
    log.info(f"best val loss {best[0]:.4f} at step {best[1]}; wrote {out / 'preds.jsonl'}")


if __name__ == "__main__":
    main()
