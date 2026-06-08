"""Scoring module for dispatch router.

Computes per-agent scores across performance, category affinity, and cost.

Scope note: ``category`` and ``affinity`` are supported extensions beyond the
original cost-optimizer spec.  Affinity measures whether an agent declares a
task category in its ``categories`` list; it is blended into the composite score
via configurable weights.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Score:
    """Immutable score breakdown for an agent-task pairing."""

    performance: float
    affinity: float
    cost: float
    composite: float


_DEFAULT_WEIGHTS = {"performance": 0.5, "affinity": 0.3, "cost": 0.2}
_COST_AWARE_WEIGHTS = {"performance": 0.4, "affinity": 0.2, "cost": 0.4}


def compute_cost_score(dollars_per_1m_tokens: float) -> float:
    """Map raw cost ($/1M tokens) to a [0, 1] score.

    Lower cost → higher score.  $5.0 maps to ~0.1 and $0.0 maps to 1.0.
    """
    if dollars_per_1m_tokens <= 0:
        return 1.0
    score = 1.0 - (dollars_per_1m_tokens / 5.0) * 0.9 - 0.005
    return max(0.01, min(1.0, score))


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total == 0:
        return {"performance": 0.0, "affinity": 0.0, "cost": 0.0}
    return {k: v / total for k, v in weights.items()}


def _compute_affinity(agent: dict, task_category: str) -> float:
    categories = agent.get("categories", [])
    if task_category in categories:
        return 0.9
    return 0.1


def score_agent(
    agent: dict,
    task_category: str,
    cost_aware: bool = False,
    weights: dict[str, float] | None = None,
) -> Score:
    """Score a single agent against a task category.

    Args:
        agent: Agent profile dict with ``performance`` and ``cost`` keys.
        task_category: Category string (e.g. ``"research"``).
        cost_aware: When ``True``, increases the cost weight in the composite.
        weights: Optional custom weight mapping overriding defaults.

    Returns:
        A :class:`Score` dataclass.

    Raises:
        KeyError: If the agent profile is missing required ``cost`` or
            ``dollars_per_1m_tokens`` fields.
    """
    perf_map = agent.get("performance", {})
    performance = perf_map.get(task_category, perf_map.get("routine", 0.0))

    affinity = _compute_affinity(agent, task_category)

    try:
        raw_cost = agent["cost"]["dollars_per_1m_tokens"]
    except (KeyError, TypeError) as exc:
        raise KeyError(
            f"Agent profile missing required cost field 'cost.dollars_per_1m_tokens': {exc}"
        ) from exc

    cost = compute_cost_score(raw_cost)

    if weights is not None:
        w = _normalize_weights(weights)
    elif cost_aware:
        w = _COST_AWARE_WEIGHTS
    else:
        w = _DEFAULT_WEIGHTS

    composite = w["performance"] * performance + w["affinity"] * affinity + w["cost"] * cost

    return Score(
        performance=performance,
        affinity=affinity,
        cost=cost,
        composite=composite,
    )
