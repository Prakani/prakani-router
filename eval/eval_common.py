"""Small helpers shared by the evaluation scripts."""

from frontier import arena_s


def arena_s_of(scores, costs):
    """RouterArena S for per-item scores and per-item USD costs."""
    return arena_s(scores.mean(), costs.mean() * 1000)
