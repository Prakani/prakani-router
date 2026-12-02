"""Per-arm P(correct) from a trained router adapter (train/train_router.py's best_adapter.pt), through d3's own
inference path: the LoRA is merged into the backbone and the trained readout replaces d3's.

    from predict import ArmScorer
    s = ArmScorer("/models/d3-mini", "runs/router-s1h2-mini")   # or a download of Prakani-Harness/prakani-router-1.0
    p = s.predict(["query text", ...])   # [n, arms], arms as in train-summary.json

Texts are cut to max_tokens from the start, as in training.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

from train_router import LORA_TARGETS, arm_questions


class ArmScorer:
    def __init__(self, base, run_dir, device="cuda:0", batch_size=16):
        os.environ["D3_FAST"] = "0"
        import torch
        from peft import LoraConfig, get_peft_model

        # each d3 package ships its own runtime: drop one loaded earlier (another base) before importing this one
        for name in [m for m in sys.modules if m.startswith(("d3_", "modeling_d3", "pipeline_d3"))]:
            del sys.modules[name]
        sys.path[:] = [p for p in sys.path if not p.startswith("/models/d3-")]
        sys.path.insert(0, base)
        from d3_runtime import D3

        run = Path(run_dir)
        if (run / "router.json").exists():  # the released layout (Hugging Face): router.json + adapter.safetensors
            from safetensors.torch import load_file
            cfg = json.loads((run / "router.json").read_text())
            self.arms, self.max_tokens, r = cfg["arms"], cfg["d3_max_tokens"], cfg["lora_r"]
            tensors = load_file(str(run / cfg["adapter"]))
            state = {"readout": tensors.pop("readout"), "lora": tensors}
        else:  # a training run: train-summary.json + best_adapter.pt
            summary = json.loads((run / "train-summary.json").read_text())
            self.arms, self.max_tokens, r = summary["arms"], summary["max_tokens"], summary["lora_r"]
            state = torch.load(run / "best_adapter.pt", map_location="cpu")
        self.batch_size = batch_size
        self.torch = torch
        self.d3 = d3 = D3.from_pretrained(base, device=device, verify="fast")
        lm = d3.backbone.language_model
        peft_lm = get_peft_model(lm, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0,
                                                target_modules=LORA_TARGETS, bias="none"))
        missing = [k for k in state["lora"] if k not in peft_lm.state_dict()]
        if missing:
            raise SystemExit(f"adapter keys not in the model: {missing[:3]}")
        peft_lm.load_state_dict(state["lora"], strict=False)
        peft_lm.merge_and_unload()  # LoRA folded into the backbone's own modules, which d3 inference uses
        d3.readout = state["readout"].to(d3.device, d3.readout.dtype)
        self.questions = arm_questions(self.arms)

    def _seqs(self, text):
        ids = self.d3.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > self.max_tokens:
            text = self.d3.tokenizer.decode(ids[:self.max_tokens])
        prep = self.d3.prepare(text, self.questions)
        if prep.errors:
            raise ValueError(f"d3 rejected a prompt: {prep.errors}")
        return [prep.sequences[f"m{k}"] for k in range(len(self.arms))]

    def predict(self, texts):
        torch, d3, k = self.torch, self.d3, len(self.arms)
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                seqs = [s for t in texts[i:i + self.batch_size] for s in self._seqs(t)]
                z = d3.logits(seqs, [2] * len(seqs))[:, :2] / d3.temperature
                out.append(torch.softmax(z.float(), -1)[:, 1].view(-1, k).cpu().numpy())
        return np.concatenate(out)
