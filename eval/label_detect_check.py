"""Check submit/label_detect.py on our own items only (docs/experiments.md 2026-12-11). No API calls.

False positives: every non-label item (all splits) as we render it, after the lettered-option parser (step 1's
existing test) has had its turn: a detection there would send a free-form question to a decision model.
Recall: val + held-out label items, rendered with our template, with instruction phrasings written for this check
(not taken from any benchmark), and bare (no instruction: must not be detected). A detection counts as correct only
when the detected set equals the item's label set.
"""
import json
import random
import sys

sys.path[:0] = ["callers", "build", "submit"]
from prompts import render  # noqa: E402
from label_detect import detect  # noqa: E402

sys.modules["router_inference"] = type(sys)("router_inference")  # prakani_router imports RouterArena's base class
for m in ("router_inference.router", "router_inference.router.base_router"):
    sys.modules[m] = type(sys)(m)
sys.modules["router_inference.router.base_router"].BaseRouter = object
from prakani_router import parse_options  # noqa: E402

PHRASINGS = [
    lambda L: f"Answer {', '.join(L[:-1])} or {L[-1]}.",
    lambda L: f"Respond with {' or '.join(repr(x) for x in L)} only.",
    lambda L: f"Reply with one word ({'/'.join(L)}).",
    lambda L: f"Your answer should be one of the following: {', '.join(L)}.",
    lambda L: f"Choose between {', '.join(L[:-1])} and {L[-1]}, and give only that word.",
    lambda L: f"Output exactly one of [{', '.join(L)}].",
    lambda L: f"Classify it as {' or '.join(x.upper() for x in L)}.",
    lambda L: f"Final answer ({' / '.join(x.capitalize() for x in L)}):",
]

# written after the detector was tuned on PHRASINGS, evaluated once (holdout of phrasings)
HOLDOUT = [
    lambda L: f"Please answer with {' or '.join(L)}.",
    lambda L: f"Give your answer as {', '.join(L[:-1])}, or {L[-1]}.",
    lambda L: f"Possible answers: {', '.join(L)}.",
    lambda L: f"Respond using exactly one word from this list: {', '.join(L)}.",
    lambda L: f"Is the correct answer {' or '.join(L)}?",
    lambda L: f"Options: {' | '.join(L)}",
    lambda L: f"Pick from: {', '.join(L)}. Respond with the label only.",
    lambda L: f"Answer ({'/'.join(L)}):",
    lambda L: f"Select one: {', '.join(L)}",
    lambda L: f"Reply \"{L[0]}\" or \"{L[1]}\"" + (f" (or \"{L[2]}\")" if len(L) > 2 else "") + ".",
]

items = [json.loads(l) for l in open("data/items_all.jsonl")]
part = {r["id"]: r["part"] for r in map(json.loads, open("data/router_s1h2_4arms.jsonl"))}

print("false positives on non-label items (after the lettered-option parser):")
tot = fp = 0
for task in sorted({i["task"] for i in items} - {"label"}):
    its = [i for i in items if i["task"] == task]
    hits = []
    for i in its:
        q = render(i)
        if parse_options(q) is None and detect(q) is not None:
            hits.append((i["id"], detect(q)))
    tot, fp = tot + len(its), fp + len(hits)
    print(f"  {task:10s} {len(hits):4d} / {len(its)}" + (f"   e.g. {hits[0]}" if hits else ""))
print(f"  all        {fp} / {tot} ({fp / tot:.2%})")


def body(i):
    return render({**i, "task": "short"}).rsplit("\n\n", 1)[0]  # the item without its answer instruction


lab = [i for i in items if i["task"] == "label" and part.get(i["id"]) in ("val", "heldout")]
print(f"\nrecall on {len(lab)} val + held-out label items (correct set / detected / missed):")
rng = random.Random(20261211)
rows = {"our template": [(i, render(i)) for i in lab],
        "bare, no instruction (should not detect)": [(i, body(i)) for i in lab]}
for k, f in enumerate(PHRASINGS):
    rows[f"phrasing {k + 1}: {f(['x', 'y', 'z'])}"] = [(i, body(i) + "\n\n" + f(i["labels"])) for i in lab]
for k, f in enumerate(HOLDOUT):
    rows[f"HOLDOUT {k + 1}: {f(['x', 'y', 'z'])}"] = [(i, body(i) + "\n\n" + f(i["labels"])) for i in lab]
rows["random phrasing per item"] = [(i, body(i) + "\n\n" + rng.choice(PHRASINGS)(i["labels"])) for i in lab]
det = {}
for name, rs in rows.items():
    got = [(i, detect(q)) for i, q in rs]
    ok = sum(d is not None and sorted(x.lower() for x in d) == sorted(x.lower() for x in i["labels"]) for i, d in got)
    n_det = sum(d is not None for _, d in got)
    print(f"  {name:62s} {ok / len(rs):6.1%} {n_det / len(rs):6.1%} {1 - n_det / len(rs):6.1%}")
    det[name] = {i["id"]: d for i, d in got}
json.dump({k: {i: v for i, v in d.items()} for k, d in det.items()}, open("runs/label_detect_hits.json", "w"))
