"""Answer multiple-choice and fixed-label items with a local vllm-sr decision model (d3 family), zero-shot, in the
same request format as callers/jev_answer.py (the item is the state, its options the criteria of one "choice"
question). Rows go to data/pool/<model>__decisions.jsonl in the same format, so eval/decision_select.py reads them;
the RouterArena price is the local-model rule (model_cost/local_pricing.yaml, 16 bits): input tokens only, since a
decision model generates no text. No API calls.

    python callers/d3_answer.py --base /models/d3-edge --size-b 0.59 --ids runs/edge_mcq_ids.txt
"""
import argparse
import json
import os
import sys
import time

from jev_answer import grade, out_path, request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--size-b", type=float, required=True, help="active parameters, billions (local pricing)")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--items", default="data/items_all.jsonl")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    model = "vllm-sr/" + os.path.basename(a.base.rstrip("/"))
    price_in = 0.0669 * a.size_b ** 0.325
    sys.path.insert(0, a.base)
    from d3_runtime import D3
    d3 = D3.from_pretrained(a.base, device=a.device, verify="fast")
    OUT = out_path(model)
    want = {l.strip() for l in open(a.ids) if l.strip()}
    items = [it for it in map(json.loads, open(a.items)) if it["id"] in want and it["task"] in ("mcq", "label")]
    done = {r["id"] for r in map(json.loads, open(OUT)) if r.get("ok")} if os.path.exists(OUT) else set()
    todo = [it for it in items if it["id"] not in done]
    print(f"{model}: {len(todo)} to run ({len(done)} cached)", flush=True)
    n = ok = 0
    with open(OUT, "a") as fh:
        for it in todo:
            body = request(it, model)
            t0 = time.time()
            try:
                j = d3.system_one(state=body["state"], questions=body["questions"])
                ans = j["answers"]["answer"]
                tin = j["usage"]["input_tokens"]
                row = {"id": it["id"], "model": model, "source": it["source"], "task": it["task"], "ok": True,
                       "extracted": ans["choice"], "probabilities": ans.get("probabilities"),
                       "score": grade(it, ans["choice"]), "input_tokens": tin, "output_tokens": 0,
                       "routerarena_usd": tin * price_in / 1e6, "latency_s": round(time.time() - t0, 3)}
                ok += 1
            except Exception as e:  # noqa: BLE001
                row = {"id": it["id"], "ok": False, "error": str(e)[:300]}
            fh.write(json.dumps(row) + "\n")
            n += 1
            if n % 500 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    print(f"ok {ok}, failed {n - ok}")


if __name__ == "__main__":
    main()
