"""Phase B2 (docs/PLAN.md): one multi-question Decisions API call per item, whose answer probabilities become routing
features. The state is the query as a router sees it (our rendering of the item, cut to MAX_CHARS); the questions
are written for this project and ask about the query, never about a dataset.

    python callers/decider_features.py --ids runs/all_router_ids.txt --max-usd 0.3

Rows: data/pool/<model>__features.jsonl, {"id", "ok", "probabilities": {question: {criterion: p}}, tokens, cost}.
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from prompts import render

URL = "https://openrouter.ai/api/alpha/decisions"
MAX_CHARS = 6000
QUESTIONS = {
    "kind": {"type": "choice", "instructions": "What kind of task does this query ask for?",
             "criteria": {"math": "a math problem with a numeric or symbolic answer",
                          "code": "writing or fixing a program",
                          "options": "picking one of the listed answer options",
                          "label": "a yes/no, true/false or other fixed-label judgement",
                          "fact": "a short factual answer (a name, date, term)",
                          "translate": "translating text",
                          "games": "a chess move or another game or puzzle",
                          "reading": "answering from a long passage given in the query",
                          "other": "something else"}},
    "difficulty": {"type": "choice", "instructions": "How hard is this query for a capable language model?",
                   "criteria": {"easy": "routine; almost any model gets it right",
                                "medium": "needs care; weaker models often slip",
                                "hard": "expert-level or many steps; even strong models often fail"}},
    "steps": {"type": "choice", "instructions": "What does answering this query mainly take?",
              "criteria": {"recall": "knowing a fact or reading it off the text",
                           "short": "a few simple steps of reasoning",
                           "long": "a long chain of calculation or deduction"}},
    "small": {"type": "choice", "instructions": "Would a small, fast language model answer this correctly?",
              "criteria": {"yes": "yes, very likely", "unsure": "it might", "no": "no, it needs a strong model"}},
}


def out_path(model):
    return f"data/pool/{model.replace('/', '__')}__features.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--items", default="data/items_all.jsonl")
    ap.add_argument("--model", default="perplexity/pplx-decider-v1.3:free")  # the only live endpoint
    ap.add_argument("--price-in", type=float, default=0.02, help="RouterArena price, USD per M input tokens")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    out = out_path(a.model)
    want = [l.strip() for l in open(a.ids) if l.strip()]
    items = {it["id"]: it for it in map(json.loads, open(a.items)) if it["id"] in set(want)}
    run_states([(i, render(items[i])) for i in want if i in items], out, a.model, a.price_in, a.workers, a.max_usd)


def run_states(jobs, out, model, price_in=0.02, workers=32, max_usd=0.1):
    """jobs: [(id, state text)]. Appends one row per id not yet answered in `out` (resumable)."""
    done = {r["id"] for r in map(json.loads, open(out)) if r.get("ok")} if os.path.exists(out) else set()
    todo = [(i, st) for i, st in jobs if i not in done]
    print(f"{model}: {len(todo)} to run ({len(done)} cached)", flush=True)
    spent, lock, stop = [0.0], threading.Lock(), threading.Event()
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "X-OpenRouter-Title": "prakani-router"}

    def work(client, iid, state):
        if stop.is_set():
            return None
        body = {"model": model, "state": state[-MAX_CHARS:], "questions": QUESTIONS}
        err = None
        for attempt in range(4):
            try:
                t0 = time.time()
                r = client.post(URL, json=body)
                if r.status_code != 200:
                    raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
                j = r.json()
                u = j.get("usage", {})
                tin = u.get("prompt_tokens") or u.get("input_tokens") or 0
                row = {"id": iid, "ok": True, "model": model,
                       "probabilities": {q: (j["answers"][q].get("probabilities") or {}) for q in QUESTIONS},
                       "choices": {q: j["answers"][q].get("choice") for q in QUESTIONS},
                       "input_tokens": tin,
                       "output_tokens": u.get("completion_tokens") or u.get("output_tokens") or 0,
                       "charged_usd": u.get("cost"), "routerarena_usd": tin * price_in / 1e6,
                       "latency_s": round(time.time() - t0, 2)}
                break
            except Exception as e:
                err = str(e)
                time.sleep(2 ** attempt)
        else:
            row = {"id": iid, "ok": False, "error": err}
        with lock:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            spent[0] += row.get("charged_usd") or 0.0
            if spent[0] >= max_usd:
                stop.set()
        return row

    with open(out, "a") as fh, httpx.Client(headers=headers, timeout=120) as client, \
            ThreadPoolExecutor(workers) as ex:
        rows = [f.result() for f in as_completed([ex.submit(work, client, i, st) for i, st in todo])]
    rows = [r for r in rows if r]
    ok = [r for r in rows if r["ok"]]
    print(f"ok {len(ok)}, failed {len(rows) - len(ok)}, actual spend ${spent[0]:.4f}")
    if ok:
        print(f"RouterArena-priced ${sum(r['routerarena_usd'] for r in ok) / len(ok) * 1000:.4f} per 1K; "
              f"mean input tokens {sum(r['input_tokens'] for r in ok) / len(ok):.0f}")
    errs = [r["error"] for r in rows if not r["ok"]]
    if errs:
        print("first error:", errs[0])

if __name__ == "__main__":
    main()
