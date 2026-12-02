"""Score-cost frontier of per-item model choice, from actual per-item scores (continuous for translation) and costs.

For a penalty lam, the choice on each item is the arm maximising score - lam * cost (USD). Sweeping lam traces the
convex hull of (mean score, mean cost) over all per-item assignments; the best RouterArena S on that hull is the
target a router can approach. It uses the item's realised scores, so it is an optimistic reference, not a forecast.
"""

import math

import numpy as np


def arena_s(acc, cost_per_1k):
    c = (math.log2(200) - math.log2(cost_per_1k)) / (math.log2(200) - math.log2(0.0044))
    return 100 * 1.1 * acc * c / (0.1 * acc + c)


def frontier(scores, costs, lams=None):
    """scores, costs: arrays [items, arms]. Returns a list of (lam, mean score, cost per 1K, S) along the hull."""
    scores, costs = np.asarray(scores, float), np.asarray(costs, float)
    lams = np.concatenate([[0.0], np.logspace(0, 6, 241)]) if lams is None else lams
    out = []
    for lam in lams:
        # ties go to the cheaper arm
        k = np.argmax(scores - lam * costs - 1e-12 * costs, axis=1)
        i = np.arange(len(scores))
        acc, cost = scores[i, k].mean(), costs[i, k].mean() * 1000
        out.append((lam, acc, cost, arena_s(acc, max(cost, 1e-6))))
    return out


def best(scores, costs):
    return max(frontier(scores, costs), key=lambda r: r[3])
