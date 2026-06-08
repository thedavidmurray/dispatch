"""Routing module for dispatch.

Selects the best agent for a task using performance, affinity, and cost scores.

Scope note: ``category`` and ``affinity`` are supported extensions beyond the
original cost-optimizer spec.  Affinity measures whether an agent declares a
task category in its ``categories`` list; it is blended into the composite score
via configurable weights.
"""

import json
from dataclasses import dataclass

from dispatch.scorer import Score, score_agent


@dataclass(frozen=True)
class RouterConfig:
    """Immutable configuration for routing decisions."""

    cost_aware: bool = False
    weights: dict[str, float] | None = None
    cost_tiers: dict[str, dict] | None = None


_DEFAULT_COST_TIERS = {
    "routine": {"performance_threshold": 0.80},
    "research": {"performance_threshold": 0.82},
    "architecture": {"performance_threshold": 0.90},
}


def load_agents(path: str) -> list[dict]:
    """Load agent profiles from a JSON file.

    Args:
        path: Path to the JSON file containing an ``agents`` top-level key.

    Returns:
        List of agent profile dicts.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file contains invalid JSON or is missing the
            ``agents`` key.
    """
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Agent profile file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in agent profile file {path}: {exc}") from exc
    try:
        return data["agents"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Agent profile file missing 'agents' key: {exc}") from exc


def _get_cost_tiers(config: RouterConfig | None) -> dict[str, dict]:
    if config is not None and config.cost_tiers is not None:
        return config.cost_tiers
    return _DEFAULT_COST_TIERS


def _get_task_category(task: dict) -> str:
    return task.get("category", "routine")


def _get_performance(agent: dict, category: str) -> float:
    """Return performance for *category*, falling back to routine, then 0.0."""
    perf = agent.get("performance", {})
    return perf.get(category, perf.get("routine", 0.0))


def _meets_threshold(agent: dict, category: str, threshold: float) -> bool:
    return _get_performance(agent, category) >= threshold


def _pick_cheapest(agents: list[dict]) -> dict:
    return min(agents, key=lambda a: a["cost"]["dollars_per_1m_tokens"])


def _pick_best_performance(agents: list[dict], category: str) -> dict:
    return max(
        agents,
        key=lambda a: _get_performance(a, category),
    )


def _tie_break(sorted_agents: list[dict], category: str) -> dict:
    """Pick the best agent when scores are tied.

    Breaks ties by cost, then performance, then deterministic id.
    """
    best = sorted_agents[0]
    for agent in sorted_agents[1:]:
        # Compare cost (cheaper wins)
        if agent["cost"]["dollars_per_1m_tokens"] < best["cost"]["dollars_per_1m_tokens"]:
            best = agent
            continue
        if agent["cost"]["dollars_per_1m_tokens"] == best["cost"]["dollars_per_1m_tokens"]:
            # Compare performance
            perf_a = _get_performance(agent, category)
            perf_b = _get_performance(best, category)
            if perf_a > perf_b:
                best = agent
                continue
            if perf_a == perf_b:
                # Deterministic alphabetically
                if agent["id"] < best["id"]:
                    best = agent
    return best


def route(
    task: dict,
    agents: list[dict],
    cost_aware: bool | None = None,
    config: RouterConfig | None = None,
) -> dict:
    """Route a task to the best agent.

    Args:
        task: Task dict with at least a ``category`` key.
        agents: List of agent profile dicts.
        cost_aware: When ``True``, use threshold-based cheapest routing.
            When ``None`` (default), the value falls back to ``config.cost_aware``.
            An explicit ``False`` overrides a config-level ``True``.
        config: Optional :class:`RouterConfig` for advanced overrides.

    Returns:
        dict with ``agent_id`` and ``score`` keys.
    """
    if not agents:
        raise ValueError("No agents available for routing")

    category = _get_task_category(task)
    cfg = config or RouterConfig()
    if cost_aware is not None:
        use_cost_aware = cost_aware
    else:
        use_cost_aware = cfg.cost_aware

    if use_cost_aware:
        tiers = _get_cost_tiers(cfg)
        tier = tiers.get(category, tiers.get("routine", {}))
        threshold = tier.get("performance_threshold", 0.0)

        qualified = [a for a in agents if _meets_threshold(a, category, threshold)]

        if qualified:
            selected = _pick_cheapest(qualified)
        else:
            selected = _pick_best_performance(agents, category)

        selected_score = score_agent(
            selected,
            task_category=category,
            cost_aware=use_cost_aware,
            weights=cfg.weights,
        )
        return {"agent_id": selected["id"], "score": selected_score}

    # Non-cost-aware: use composite score with tie-breaking
    scored = []
    for agent in agents:
        s = score_agent(
            agent,
            task_category=category,
            cost_aware=False,
            weights=cfg.weights,
        )
        scored.append((agent, s))

    # Sort by composite descending, then apply tie-break
    scored.sort(key=lambda x: x[1].composite, reverse=True)
    top_score = scored[0][1].composite
    top_agents = [a for a, s in scored if s.composite == top_score]
    selected = _tie_break(top_agents, category)

    selected_score = next(s for a, s in scored if a["id"] == selected["id"])
    return {"agent_id": selected["id"], "score": selected_score}
