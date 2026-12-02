"""Answer a RouterArena prediction file with our own caller (callers/pool.py: same settings as our labels), writing
rows in RouterArena's cache format, so RouterArena's llm_inference/run.py picks them up instead of calling the model.

    python submit/fill_answers.py --predictions /routerarena/router_inference/predictions/<router>.json \
        --out data/ra_cache --max-usd 1.0

RouterArena's prompts are only sent to the chosen model here (inference); they are never stored for training.
Output: <out>/<model with / -> _>.jsonl, appended and resumable (successful rows are not re-asked).
"""

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from pool import POOL, call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", default="data/ra_cache")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    preds = json.load(open(a.predictions))
    os.makedirs(a.out, exist_ok=True)
    by_model = {}
    for p in preds:
        by_model.setdefault(p["prediction"], []).append(p)
    spent, lock, stop = [0.0], threading.Lock(), threading.Event()
    for model, rows in by_model.items():
        if model not in POOL:  # e.g. typesafe/jev-1.14: its rows come from submit/jev_rows.py
            print(f"{model}: not a chat arm, skipped", flush=True)
            continue
        path = f"{a.out}/{model.replace('/', '_')}.jsonl"
        done = set()
        if os.path.exists(path):
            done = {json.loads(l)["global_index"] for l in open(path) if json.loads(l).get("success")}
        todo = [p for p in rows if p["global index"] not in done]
        print(f"{model}: {len(todo)} to run ({len(done)} cached)", flush=True)
        fh = open(path, "a")

        def work(p):
            if stop.is_set():
                return None
            res = call(model, p["prompt"], key)
            row = {"global_index": p["global index"], "question": p["prompt"], "llm_selected": model,
                   "generated_answer": res.get("response", ""), "success": res["ok"],
                   "token_usage": {"input_tokens": res.get("input_tokens", 0),
                                   "output_tokens": res.get("output_tokens", 0),
                                   "total_tokens": res.get("input_tokens", 0) + res.get("output_tokens", 0)},
                   "provider": "openrouter:" + str(res.get("provider")), "error": res.get("error"),
                   "finish_reason": res.get("finish_reason"), "charged_usd": res.get("charged_usd")}
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                spent[0] += res.get("charged_usd") or 0.0
                if spent[0] >= a.max_usd:
                    stop.set()
            return row

        ok = bad = 0
        with ThreadPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(work, p) for p in todo]):
                r = f.result()
                if r:
                    ok += r["success"]
                    bad += not r["success"]
        fh.close()
        print(f"  ok {ok}, failed {bad}, actual spend ${spent[0]:.4f}", flush=True)
        if stop.is_set():
            print("stopped: --max-usd reached")
            break


if __name__ == "__main__":
    main()
