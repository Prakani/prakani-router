"""Report paired outcomes of the predeclared external code comparison."""
import json
import sys
from collections import defaultdict

from grade import grade
from pool import cache_path, prompt_hash
from prompts import render

ids = set(open('runs/code_compare_ids.txt').read().split())
items = {x['id']: x for x in map(json.loads, open('data/items.jsonl')) if x['id'] in ids}
arms = ['deepseek/deepseek-v4.1-flash', 'google/gemma-4-31b-it', 'z-ai/glm-5.3-flash']
if len(sys.argv) > 1:
    arms = sys.argv[1:]
runs = {}
for arm in arms:
    path = cache_path(arm)
    try:
        rows = [r for r in map(json.loads, open(path)) if r.get('ok') and r['id'] in ids
                and r.get('prompt_sha') == prompt_hash(render(items[r['id']]))]
    except FileNotFoundError:
        rows = []
    runs[arm] = {r['id']: r for r in rows}
common = set.intersection(*(set(v) for v in runs.values()))
groups = defaultdict(list)
for i in common:
    scores = [grade(items[i], runs[arm][i]['response'])['score'] for arm in arms]
    if any(v is None for v in scores):
        continue
    groups[(items[i]['split'], items[i]['difficulty'])].append(i)
    groups[(items[i]['split'], 'all')].append(i)
for key, selected in sorted(groups.items()):
    print(*key, 'n=', len(selected))
    for arm in arms:
        scores = [grade(items[i], runs[arm][i]['response'])['score'] for i in selected]
        cost = sum(runs[arm][i]['routerarena_usd'] for i in selected) / len(selected) * 1000
        truncated = sum(runs[arm][i].get('finish_reason') == 'length' for i in selected)
        print(f'  {arm}: pass={sum(scores)/len(scores):.3f}, ${cost:.3f}/1K, truncated={truncated}')
print('common responses:', len(common), 'of', len(ids))
