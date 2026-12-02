"""Compare the fixed jev/Gemma cascade with v4.1 on external multiple-choice sources."""
import json
from collections import defaultdict

from grade import grade
from pool import cache_path, prompt_hash
from prompts import render

items = {x['id']: x for x in map(json.loads, open('data/items.jsonl'))}
ids = set(open('runs/stage1_ids.txt').read().split())
arms = ['deepseek/deepseek-v4.1-flash', 'google/gemma-4-31b-it']
rows = {}
for arm in arms:
    rows[arm] = {r['id']: r for r in map(json.loads, open(cache_path(arm)))
                 if r.get('ok') and r['id'] in ids and r.get('prompt_sha') == prompt_hash(render(items[r['id']]))}
jev = {r['id']: r for r in map(json.loads, open('data/pool/typesafe__jev-1.14__decisions.jsonl'))
       if r.get('ok') and r['id'] in ids}
groups = defaultdict(list)
for i in ids & set(jev) & set(rows[arms[0]]) & set(rows[arms[1]]):
    it = items[i]
    if it['task'] != 'mcq':
        continue
    j = jev[i]
    probs = j.get('probabilities') or {}
    if not probs:
        continue
    confidence = max(probs.values())
    v = rows[arms[0]][i]
    g = rows[arms[1]][i]
    jscore = float(j['extracted'] == it['answer'])
    gs = grade(it, g['response'])['score']
    vs = grade(it, v['response'])['score']
    groups[(it['source'], it['split'])].append((jscore if confidence >= .70 else gs, vs, confidence < .70))
for (src, split), vals in sorted(groups.items()):
    if src not in ('mmlu_pro', 'medmcqa', 'mmlu', 'arc_challenge'):
        continue
    n = len(vals)
    print(f'{src:15} {split:7} n={n:3} cascade={sum(x[0] for x in vals)/n:.3f} '
          f'v4.1={sum(x[1] for x in vals)/n:.3f} escalated={sum(x[2] for x in vals)/n:.3f}')
