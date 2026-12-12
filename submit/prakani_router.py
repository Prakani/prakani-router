# SPDX-FileCopyrightText: Copyright contributors to the RouterArena project
# SPDX-License-Identifier: Apache-2.0

"""Prakani Router 1.2: a decision model answers multiple-choice and fixed-label questions when a second decision
model backs it with enough confidence; a learned router picks the model for everything else.

For each query:
1. If the query lists lettered options (lines "A. ...", "B) ...", "(C) ...", "D: ...", "[E] ...", in order from A,
   at least two), or else states an explicit fixed answer set ("yes or no", "true or false", "one of: a, b, c";
   prakani_label_detect.py, new in 1.2), TypeSafe jev-1.14 and Liquid d1.3-ultra are each asked, through
   OpenRouter's Decisions API, which option is correct: the whole query is the state, the options (or the labels, as
   the query writes them) are the criteria. Their option probabilities are
   averaged; if the top averaged option is jev's own choice and its averaged probability is >= THRESHOLD, jev answers
   ("\\boxed{<letter>}", or "\\boxed{<label>}") and d1.3-ultra's call is recorded in the row's router_usage. Otherwise both calls are
   recorded in router_usage and step 2 picks the model. (d1.3-ultra reports no output tokens, so it never answers.)
2. The router (https://github.com/Prakani/prakani-router, weights Prakani-Harness/prakani-router-1.0) predicts, for
   each of deepseek-v4-flash, gemma-4-31b-it, deepseek-v4.1-flash and gemini-3.8-flash, the probability that it
   answers the query correctly (mean of an embeddinggemma-2 ridge and a LoRA fine-tune of vllm-sr/d3-mini) and its
   cost (embedding ridge), and picks the model maximising P(correct) - 50.1 * cost (1.1: 45; re-chosen on our val
   split at RouterArena's 2026-12-08 prices). Both router models run locally;
   their calls are recorded in router_usage (google/embeddinggemma-2, vllm-sr/d3-mini) by prakani-router's
   submit/router_usage.py, priced by the local-model rule.

The router's choices are computed by the prakani-router repo (submit/route_arena.py, GPU) and read here from a cache
keyed by the query's SHA-1. Every choice (decision models, THRESHOLD, cost weight, checkpoints, router mix) was made
on a validation split of our own data (public benchmarks, RouterArena-overlapping prompts removed); no RouterArena
data was used to train or tune.

Lettered detection reads only the query's own option list. Label detection reads only an explicit answer set in the
last part of the query; its patterns were written from ordinary English and checked on our own items only.
Decisions are cached per model (JSONL, keyed by the query's SHA-1) so a re-run never calls a model twice for the same
query; prakani-router's submit/jev_rows.py turns the caches into answers and router_usage.
"""

import hashlib
import json
import os
import re
import threading
import time

import httpx

from router_inference.router.base_router import BaseRouter

try:
    from router_inference.router.prakani_label_detect import detect as detect_labels
except ImportError:  # running inside the prakani-router repo (submit/label_detect.py)
    from label_detect import detect as detect_labels

JEV = "typesafe/jev-1.14"
D13 = "liquid/d1.3-ultra"
DECIDERS = [JEV, D13]  # jev answers; d1.3-ultra only votes
ARMS = ["deepseek/deepseek-v4-flash", "google/gemma-4-31b-it", "deepseek/deepseek-v4.1-flash",
        "google/gemini-3.8-flash"]
THRESHOLD = 0.60  # on the mean of the two models' probabilities (chosen on our val split)
DECISIONS = os.environ.get("PRAKANI_ROUTER_DECISIONS", "router_inference/cache/prakani_router_decisions.jsonl")
URL = "https://openrouter.ai/api/alpha/decisions"
CACHES = {JEV: os.environ.get("PRAKANI_JEV_CACHE", "router_inference/cache/prakani_jev_decisions.jsonl"),
          D13: os.environ.get("PRAKANI_D13_CACHE", "router_inference/cache/prakani_d13_decisions.jsonl")}
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

_OPTION = re.compile(r"^\s*[\(\[]?([A-Z])\s*[\.\)\]:]\s*(\S.*?)\s*$")


MAX_CONTINUATION = 3  # lines inside one option (an option text with line breaks)


def parse_options(query: str):
    """The query's last run of lettered option lines, in order from A, as {letter: text}; None if there is no run of
    at least two. Blank lines between options are allowed; up to MAX_CONTINUATION other lines between two options are
    part of the earlier option (only when the next letter does follow), so lines after the last option end the run."""
    runs, cur, pending = [], {}, []

    def close():
        if len(cur) >= 2:
            runs.append(dict(cur))

    for line in query.splitlines():
        if not line.strip():
            continue
        m = _OPTION.match(line)
        if m and cur and m.group(1) == LETTERS[len(cur)]:
            if pending:
                last = LETTERS[len(cur) - 1]
                cur[last] = " ".join([cur[last]] + pending)
            cur[m.group(1)], pending = m.group(2), []
        elif m and m.group(1) == "A":
            close()
            cur, pending = {"A": m.group(2)}, []
        elif cur and len(pending) < MAX_CONTINUATION:
            pending.append(line.strip())
        else:
            close()
            cur, pending = {}, []
    close()
    return runs[-1] if runs else None


def step1_options(query: str):
    """(criteria, is_label_set): the query's lettered options, else its explicit label set, else (None, False)."""
    options = parse_options(query)
    if options is not None:
        return options, False
    found = detect_labels(query)
    return ({x: x for x in found}, True) if found else (None, False)


def query_key(query: str) -> str:
    return hashlib.sha1(query.encode()).hexdigest()


class PrakaniRouter(BaseRouter):
    def __init__(self, router_name: str):
        super().__init__(router_name)
        self._lock = threading.Lock()
        self._cache = {m: {} for m in DECIDERS}
        for m, path in CACHES.items():
            if os.path.exists(path):
                for line in open(path):
                    r = json.loads(line)
                    self._cache[m][r["key"]] = r
        self._client = None
        self._arm = {}
        if os.path.exists(DECISIONS):
            for line in open(DECISIONS):
                r = json.loads(line)
                self._arm[r["key"]] = r["arm"]

    def _route(self, query: str) -> str:
        key = query_key(query)
        if key not in self._arm:
            raise KeyError(f"no router decision for query {key}: run prakani-router submit/route_arena.py "
                           f"and copy its output to {DECISIONS}")
        return self._arm[key]

    def _decide(self, model: str, query: str, options: dict, labels: bool = False) -> dict:
        key = query_key(query)
        if key in self._cache[model]:
            return self._cache[model][key]
        if self._client is None:
            self._client = httpx.Client(
                headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                         "X-OpenRouter-Title": "prakani-router"}, timeout=120)
        body = {"model": model, "state": query, "questions": {"answer": {
            "type": "choice",
            "instructions": "Which answer is correct?" if labels else "Which option correctly answers the question?",
            "criteria": {k: v[:2000] for k, v in options.items()}}}}
        err = None
        for attempt in range(4):
            try:
                r = self._client.post(URL, json=body)
                if r.status_code != 200:
                    raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
                j = r.json()
                ans, u = j["answers"]["answer"], j.get("usage", {})
                row = {"key": key, "choice": ans["choice"], "probabilities": ans.get("probabilities") or {},
                       "input_tokens": u.get("prompt_tokens") or u.get("input_tokens") or 0,
                       "output_tokens": u.get("completion_tokens") or u.get("output_tokens") or 0,
                       "charged_usd": u.get("cost"), "options": sorted(options)}
                break
            except Exception as e:  # retried; a query not decided by both models goes to the router
                err = str(e)
                time.sleep(2 ** attempt)
        else:
            return {"key": key, "choice": None, "probabilities": {}, "error": err}
        with self._lock:
            self._cache[model][key] = row
            os.makedirs(os.path.dirname(CACHES[model]) or ".", exist_ok=True)
            with open(CACHES[model], "a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    def _get_prediction(self, query: str) -> str:
        options, labels = step1_options(query)
        if options is not None:
            ds = {m: self._decide(m, query, options, labels) for m in DECIDERS}
            if all(d.get("choice") in options for d in ds.values()):
                mean = {o: sum(d["probabilities"].get(o, 0.0) for d in ds.values()) / len(ds) for o in options}
                best = max(mean, key=mean.get)
                if mean[best] >= THRESHOLD and ds[JEV]["choice"] == best:
                    return JEV
        return self._route(query)


def prefetch(split: str, workers: int = 16, max_usd: float = 1.0) -> None:
    """Call both decision models for every multiple-choice or fixed-label query of a split in parallel, filling the decision caches,
    so that generate_prediction_file.py (one query at a time) only reads them. Same calls as _get_prediction."""
    from concurrent.futures import ThreadPoolExecutor

    from router_inference.generate_prediction_file import load_dataset

    router = PrakaniRouter("prakani-router")
    queries = [e.get("prompt_formatted") or e.get("prompt") for e in load_dataset(split)]
    todo = [(m, q, o, lab) for q in dict.fromkeys(queries) for o, lab in [step1_options(q)] if o for m in DECIDERS
            if query_key(q) not in router._cache[m]]
    print(f"{split}: {len(queries)} queries, {len(todo)} decision calls to make", flush=True)
    spent, failed = [0.0], [0]
    stop = threading.Event()

    def work(qo):
        if stop.is_set():
            return
        d = router._decide(*qo)
        with router._lock:
            spent[0] += d.get("charged_usd") or 0.0
            failed[0] += d.get("choice") is None
            if spent[0] >= max_usd:
                stop.set()

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    print(f"done: {failed[0]} failed, ${spent[0]:.4f} charged" + (" (stopped at max_usd)" if stop.is_set() else ""))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    prefetch(a.split, a.workers, a.max_usd)
