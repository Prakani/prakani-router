"""Grade code answers by running their tests, in the `sandbox` service only (no network, project mounted read-only,
no API key): model-written code is never run anywhere else.

    docker compose run --rm -T sandbox callers/run_code.py

Reads every pool cache in data/pool/, finds answered code items without a grade, extracts the last ```python block,
runs it on the item's tests (data/code_tests/<id>.json.gz) and appends {key, id, score, detail} to
/out/code_grades.jsonl (data/code_grades/code_grades.jsonl on the host). Score 1 only if every test passes; it stops at the first
failure. Each test runs in a fresh process with CPU-time, memory, file-size and process limits, in an empty temp dir.

stdin items: the program's stdout must match the expected output line by line (trailing whitespace ignored; numbers
compared with tolerance 1e-6 when the text differs). functional items: Solution().<func_name>(*args), args parsed as one
JSON value per line of the test input, result compared to the JSON expected output.
"""

import argparse
import glob
import gzip
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

from grade import response_key

PRELUDE = """import sys, os, math, re, heapq, bisect, itertools, functools, collections, string, random, operator
from typing import *
from collections import *
from itertools import *
from functools import *
from heapq import *
from bisect import *
from math import *
sys.setrecursionlimit(1 << 20)
"""

HARNESS = """
import json as _json, sys as _sys
_args = [_json.loads(l) for l in open(_sys.argv[1]).read().splitlines() if l.strip()]
_res = Solution().{func}(*_args)
print(_json.dumps(_res))
"""


def extract(text):
    blocks = re.findall(r"```(?:python|py|python3)?[^\n]*\n(.*?)```", text or "", flags=re.S)
    return blocks[-1] if blocks else None


def limits(cpu_s, mem_mb):
    def f():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        os.setsid()
    return f


def _num(tok):
    try:
        return float(tok)
    except ValueError:
        return None


def same_stdout(got, want):
    g = [l.rstrip() for l in got.strip().splitlines()]
    w = [l.rstrip() for l in want.strip().splitlines()]
    if g == w:
        return True
    if len(g) != len(w):
        return False
    for a, b in zip(g, w):
        ta, tb = a.split(), b.split()
        if ta == tb:
            continue
        if len(ta) != len(tb):
            return False
        for x, y in zip(ta, tb):
            if x != y:
                nx, ny = _num(x), _num(y)
                if nx is None or ny is None or abs(nx - ny) > 1e-6 * max(1.0, abs(ny)):
                    return False
    return True


def same_json(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
        except (TypeError, ValueError):
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_json(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_json(a[k], b[k]) for k in a)
    return a == b


def run_item(item, text, tests_dir, cpu_s, mem_mb):
    code = extract(text)
    if code is None:
        return 0.0, "no code block"
    tests = json.loads(gzip.open(f"{tests_dir}/{item['id'].replace(':', '_')}.json.gz").read())
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "sol.py")
        body = PRELUDE + code
        if item["kind"] == "functional":
            body += HARNESS.format(func=item["func_name"])
        open(src, "w").write(body)
        for k, t in enumerate(tests):
            argv = [sys.executable, "-I", src]
            stdin = t["input"]
            if item["kind"] == "functional":
                open(os.path.join(d, "args.txt"), "w").write(t["input"])
                argv.append(os.path.join(d, "args.txt"))
                stdin = ""
            try:
                p = subprocess.run(argv, input=stdin, capture_output=True, text=True, cwd=d, env={"PATH": "/usr/bin:/bin"},
                                   timeout=cpu_s * 2 + 2, preexec_fn=limits(cpu_s, mem_mb))
            except subprocess.TimeoutExpired:
                return 0.0, f"test {k}: timeout"
            if p.returncode != 0:
                return 0.0, f"test {k}: exit {p.returncode}: {p.stderr.strip().splitlines()[-1][:200] if p.stderr.strip() else ''}"
            if item["kind"] == "functional":
                try:
                    ok = same_json(json.loads(p.stdout.strip().splitlines()[-1]), json.loads(t["output"]))
                except (json.JSONDecodeError, IndexError):
                    ok = False
            else:
                ok = same_stdout(p.stdout, t["output"])
            if not ok:
                return 0.0, f"test {k}: wrong answer"
    return 1.0, f"passed {len(tests)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--pool", default="data/pool")
    ap.add_argument("--tests-dir", default="data/code_tests")
    ap.add_argument("--out", default="/out/code_grades.jsonl")
    ap.add_argument("--cpu-s", type=int, default=6, help="CPU seconds per test")
    ap.add_argument("--mem-mb", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=os.cpu_count() // 2)
    a = ap.parse_args()
    items = {}
    for l in open(a.items):
        it = json.loads(l)
        if it["task"] == "code":
            items[it["id"]] = it
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["key"] for l in open(a.out)}
    todo = {}
    for path in glob.glob(f"{a.pool}/*.jsonl"):
        for l in open(path):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if r.get("ok") and r["id"] in items and "response" in r:  # skip non-answer caches (features, decisions)
                key = response_key(r["id"], r["response"])
                if key not in done:
                    todo[key] = (r["id"], r["response"])
    print(f"{len(todo)} code answers to run ({len(done)} graded before)", flush=True)
    n = passed = 0
    with open(a.out, "a") as fh, ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_item, items[i], t, a.tests_dir, a.cpu_s, a.mem_mb): (k, i) for k, (i, t) in todo.items()}
        for f in as_completed(futs):
            k, i = futs[f]
            try:
                score, detail = f.result()
            except Exception as e:  # a harness failure is not the model's fault: leave it ungraded
                print(f"  {i}: runner error {e}", flush=True)
                continue
            fh.write(json.dumps({"key": k, "id": i, "score": score, "detail": detail}) + "\n")
            fh.flush()
            n += 1
            passed += score
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} run, {passed / n:.1%} passed", flush=True)
    print(f"ran {n}: {passed:.0f} passed")


if __name__ == "__main__":
    main()
