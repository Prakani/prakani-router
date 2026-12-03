"""Answer multiple-choice and fixed-label items with TypeSafe jev (a decision model) via OpenRouter's Decisions API:
the item's context and question are the state, its options (or labels) the criteria of one "choice" question; jev
returns a probability per option and we take the most likely one.

    python callers/jev_answer.py --ids runs/stage1_ids.txt --max-usd 0.25
    python callers/jev_answer.py --ids runs/decision_ids.txt --model perplexity/pplx-decider-v1.3:free --price-in 0.02 ...

Rows go to data/pool/<model>__decisions.jsonl in the pool-cache format (score graded here, RouterArena price:
--price-in USD per million input tokens, output free), so eval/pool_report.py-style comparisons can read them.
Any decision model on the Decisions API works; the default is typesafe/jev-1.14.
"""

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from prompts import ASK
from sources import LETTERS

URL = "https://openrouter.ai/api/alpha/decisions"
MODEL = "typesafe/jev-1.14"
PRICE_IN = 0.042  # RouterArena model_profiles.yaml, USD per million input tokens; output is free


def out_path(model):
    return f"data/pool/{model.replace('/', '__')}__decisions.jsonl"


def request(it, model=MODEL):
    state = "\n\n".join(p for p in [it.get("context") or "", it["question"], ASK.get(it["source"], "")] if p)
    if it["task"] == "mcq":
        crit = {LETTERS[i]: str(o)[:2000] or "(empty)" for i, o in enumerate(it["options"])}
        instr = "Which option correctly answers the question?"
    else:
        crit = {lab: lab for lab in it["labels"]}
        instr = "Which answer is correct?"
    return {"model": model, "state": state, "questions": {"answer": {"type": "choice", "instructions": instr,
                                                                     "criteria": crit}}}


def grade(it, choice):
    if it["task"] == "mcq":
        return float(choice == it["answer"])
    return float(str(choice).strip().lower() == str(it["answer"]).strip().lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--price-in", type=float, default=PRICE_IN,
                    help="RouterArena-style price, USD per million input tokens (output is free)")
    a = ap.parse_args()
    OUT = out_path(a.model)
    key = os.environ["OPENROUTER_API_KEY"]
    want = {l.strip() for l in open(a.ids) if l.strip()}
    items = [it for it in map(json.loads, open(a.items)) if it["id"] in want and it["task"] in ("mcq", "label")]
    done = set()
    if os.path.exists(OUT):
        done = {r["id"] for r in map(json.loads, open(OUT)) if r.get("ok")}
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(todo)} to run ({len(done)} cached)", flush=True)
    spent, lock, stop = [0.0], threading.Lock(), threading.Event()
    headers = {"Authorization": f"Bearer {key}", "X-OpenRouter-Title": "prakani-router"}

    def work(client, it):
        if stop.is_set():
            return None
        body, err = request(it, a.model), None
        for attempt in range(4):
            try:
                t0 = time.time()
                r = client.post(URL, json=body)
                if r.status_code != 200:
                    raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
                j = r.json()
                ans = j["answers"]["answer"]
                u = j.get("usage", {})
                tin = u.get("prompt_tokens") or u.get("input_tokens") or 0
                tout = u.get("completion_tokens") or u.get("output_tokens") or 0  # reported, priced at $0
                row = {"id": it["id"], "model": a.model, "source": it["source"], "task": it["task"], "ok": True,
                       "extracted": ans["choice"], "probabilities": ans.get("probabilities"),
                       "score": grade(it, ans["choice"]), "input_tokens": tin, "output_tokens": tout,
                       "usage": u, "charged_usd": u.get("cost"), "routerarena_usd": tin * a.price_in / 1e6,
                       "jev_model": j.get("model"), "latency_s": round(time.time() - t0, 2)}
                break
            except Exception as e:
                err = str(e)
                time.sleep(2 ** attempt)
        else:
            row = {"id": it["id"], "ok": False, "error": err}
        with lock:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            spent[0] += row.get("charged_usd") or 0.0
            if spent[0] >= a.max_usd:
                stop.set()
        return row

    with open(OUT, "a") as fh, httpx.Client(headers=headers, timeout=120) as client, \
            ThreadPoolExecutor(a.workers) as ex:
        rows = [f.result() for f in as_completed([ex.submit(work, client, it) for it in todo])]
    rows = [r for r in rows if r]
    ok = [r for r in rows if r["ok"]]
    print(f"ok {len(ok)}, failed {len(rows) - len(ok)}, actual spend ${spent[0]:.4f}")
    if ok:
        print(f"accuracy {sum(r['score'] for r in ok) / len(ok):.3f}; RouterArena-priced "
              f"${sum(r['routerarena_usd'] for r in ok) / len(ok) * 1000:.4f} per 1K")
    errs = [r["error"] for r in rows if not r["ok"]]
    if errs:
        print("first error:", errs[0])


if __name__ == "__main__":
    main()
