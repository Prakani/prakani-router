"""Query embeddings from vllm-sr/vela3.1-pico-150m's encoder (frozen), for a lite router: one encoder pass per query,
mean-pooled last hidden state (and the first token's), same query text as the embeddinggemma ridges
(baseline.query_text), truncated to --max-len tokens. Cache: data/emb/vela3.1-pico-150m-{mean,first}.npz in the
format baseline.embed reads. No API calls.

    python eval/vela_embed.py --device cuda
"""
import argparse
import json
import sys

import numpy as np
import torch

from baseline import query_text

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="/models/vela3.1-pico-150m")
ap.add_argument("--data", default="data/router_s1h2_4arms.jsonl")
ap.add_argument("--items", default="data/items_all.jsonl")
ap.add_argument("--device", default="cuda")
ap.add_argument("--max-len", type=int, default=1024)
ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()

sys.path.insert(0, a.base)
from vela3_encoder import DecisionEncoder  # noqa: E402

m = DecisionEncoder.load(a.base, device=a.device)
ids = [json.loads(l)["id"] for l in open(a.data)]
items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
texts = [query_text(items[i]) for i in ids]
mean, first = [], []
with torch.no_grad():
    for s in range(0, len(texts), a.batch):
        enc = m.tok(texts[s:s + a.batch], add_special_tokens=True, truncation=True, max_length=a.max_len,
                    padding=True, return_tensors="pt")
        h = m.encoder(input_ids=enc["input_ids"].to(a.device),
                      attention_mask=enc["attention_mask"].to(a.device)).last_hidden_state.float()
        msk = enc["attention_mask"].to(a.device).unsqueeze(-1).float()
        mean.append(((h * msk).sum(1) / msk.sum(1)).cpu().numpy())
        first.append(h[:, 0].cpu().numpy())
for name, e in (("mean", mean), ("first", first)):
    e = np.concatenate(e)
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    np.savez(f"data/emb/vela3.1-pico-150m-{name}.npz", ids=np.array(ids), emb=e)
    print(name, e.shape)
