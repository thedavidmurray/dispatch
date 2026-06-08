"""Integration tests for cost-aware routing decisions in dispatch.router."""

import pytest
from dispatch.router import route, RouterConfig, load_agents
from dispatch.scorer import Score


class TestRouteBasic:
    def test_route_returns_agent_id(self, agents):
        task = {"category": "research", "description": "foo"}
        result = route(task, agents)
        assert isinstance(result, dict)
        assert "agent_id" in result
        assert any(a["id"] == result["agent_id"] for a in agents)

    def test_route_returns_score_breakdown(self, agents):
        task = {"category": "coding", "description": "bar"}
        result = route(task, agents)
        assert "score" in result
        assert isinstance(result["score"], Score)

    def test_route_with_empty_agents_raises(self):
        with pytest.raises(ValueError, match="No agents"):
            route({"category": "research"}, [])


class TestRouteCostAware:
    def test_cost_aware_prefers_cheap_model_meeting_threshold(self, agents):
        task = {"category": "routine", "description": "simple task"}
        result = route(task, agents, cost_aware=True)
        # Routine threshold = 0.80; cheapest agent meeting it should win
        selected = next(a for a in agents if a["id"] == result["agent_id"])
        assert selected["performance"]["routine"] >= 0.80
        # The cheapest above threshold is llama-3-70b at $0.40
        assert result["agent_id"] == "llama-3-70b"

    def test_cost_aware_research_prefers_cheap_over_best(self, agents):
        task = {"category": "research", "description": "investigate"}
        result = route(task, agents, cost_aware=True)
        # Research threshold = 0.82
        selected = next(a for a in agents if a["id"] == result["agent_id"])
        assert selected["performance"]["research"] >= 0.82
        # cheapest above 0.82 is gemini-2.5-pro at $1.25 (claude is $3.00, gpt-4o is $5.00)
        assert result["agent_id"] == "gemini-2.5-pro"

    def test_cost_aware_architecture_needs_high_performance(self, agents):
        task = {"category": "architecture", "description": "design system"}
        result = route(task, agents, cost_aware=True)
        # Architecture threshold = 0.90
        selected = next(a for a in agents if a["id"] == result["agent_id"])
        assert selected["performance"]["architecture"] >= 0.90
        # Above 0.90: gpt-4o ($5.00), claude-sonnet ($3.00), gemini ($1.25)
        # cheapest is gemini-2.5-pro
        assert result["agent_id"] == "gemini-2.5-pro"

    def test_cost_aware_falls_back_when_no_agent_meets_threshold(self, agents):
        """If threshold is impossibly high, fall back to best performance."""
        task = {"category": "routine", "description": "x"}
        config = RouterConfig(
            cost_aware=True,
            cost_tiers={"routine": {"performance_threshold": 0.99}},
        )
        result = route(task, agents, config=config)
        # No agent meets 0.99; fallback to best performance agent
        best_perf = max(agents, key=lambda a: a["performance"]["routine"])
        assert result["agent_id"] == best_perf["id"]

    def test_cost_aware_disabled_uses_composite_score(self, agents):
        task = {"category": "architecture", "description": "design"}
        result = route(task, agents, cost_aware=False)
        # With cost_aware=False, composite score wins; gemini has great perf + low cost
        # But gpt-4o has slightly higher architecture perf; depends on weights
        selected = next(a for a in agents if a["id"] == result["agent_id"])
        assert selected["performance"]["architecture"] >= 0.90


class TestRouterConfig:
    def test_custom_config_overrides_defaults(self, agents):
        config = RouterConfig(
            cost_aware=True,
            weights={"performance": 0.1, "affinity": 0.1, "cost": 0.8},
        )
        task = {"category": "routine", "description": "x"}
        result = route(task, agents, config=config)
        # With 80% cost weight, should pick absolute cheapest regardless of threshold
        cheapest = min(agents, key=lambda a: a["cost"]["dollars_per_1m_tokens"])
        assert result["agent_id"] == cheapest["id"]

    def test_load_agents_from_file(self):
        loaded = load_agents("agents.json")
        assert isinstance(loaded, list)
        assert len(loaded) >= 4
        assert all("id" in a and "cost" in a for a in loaded)


class TestLoadAgentsErrorHandling:
    def test_load_agents_missing_file_raises(self):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_agents("nonexistent.json")

    def test_load_agents_invalid_json_raises(self, tmp_path):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("{not json")
        with pytest.raises(ValueError, match="Invalid JSON"):
            load_agents(str(bad_file))

    def test_load_agents_missing_agents_key_raises(self, tmp_path):
        bad_file = tmp_path / "no_agents.json"
        bad_file.write_text('{"tiers": []}')
        with pytest.raises(ValueError, match="missing 'agents' key"):
            load_agents(str(bad_file))


class TestExplicitCostAwareOverride:
    def test_explicit_false_overrides_config_true(self, agents):
        """An explicit cost_aware=False should override config.cost_aware=True."""
        task = {"category": "routine", "description": "x"}
        config = RouterConfig(cost_aware=True)
        result = route(task, agents, cost_aware=False, config=config)
        # With cost_aware=False, composite score decides; llama-3-70b is cheapest
        # but may not win due to lower performance.  The key assertion is that
        # cost_aware mode is NOT active (threshold-based cheapest).
        # In composite mode with default weights, the winner should be the best
        # balance of perf/affinity/cost.
        selected = next(a for a in agents if a["id"] == result["agent_id"])
        # llama-3-70b has the lowest performance, so it should not win in composite mode
        assert selected["id"] != "llama-3-70b"


class TestTieBreaking:
    def test_tie_breaks_by_cost_when_performance_equal(self, make_agent):
        """When two agents have identical performance, cheaper wins."""
        agents = [
            make_agent(
                agent_id="a1", categories=["routine"],
                performance={"routine": 0.85}, dollars_per_1m_tokens=2.0,
            ),
            make_agent(
                agent_id="a2", categories=["routine"],
                performance={"routine": 0.85}, dollars_per_1m_tokens=1.0,
            ),
        ]
        task = {"category": "routine", "description": "x"}
        config = RouterConfig(weights={"performance": 1.0, "affinity": 0.0, "cost": 0.0})
        result = route(task, agents, config=config)
        assert result["agent_id"] == "a2"

    def test_tie_breaks_by_performance_when_cost_equal(self, make_agent):
        """When two agents have identical cost, better performance wins."""
        agents = [
            make_agent(
                agent_id="a2", categories=["routine"],
                performance={"routine": 0.85}, dollars_per_1m_tokens=1.0,
            ),
            make_agent(
                agent_id="a1", categories=["routine"],
                performance={"routine": 0.90}, dollars_per_1m_tokens=1.0,
            ),
        ]
        task = {"category": "routine", "description": "x"}
        config = RouterConfig(weights={"performance": 0.0, "affinity": 0.0, "cost": 1.0})
        result = route(task, agents, config=config)
        assert result["agent_id"] == "a1"

    def test_deterministic_tie_break_identical_scores(self, make_agent):
        """When everything is identical, alphabetically first agent wins."""
        agents = [
            make_agent(
                agent_id="b", categories=["routine"],
                performance={"routine": 0.80}, dollars_per_1m_tokens=1.0,
            ),
            make_agent(
                agent_id="a", categories=["routine"],
                performance={"routine": 0.80}, dollars_per_1m_tokens=1.0,
            ),
        ]
        task = {"category": "routine", "description": "x"}
        config = RouterConfig(weights={"performance": 0.0, "affinity": 0.0, "cost": 1.0})
        result = route(task, agents, config=config)
        assert result["agent_id"] == "a"


class TestEdgeCases:
    def test_single_agent_always_wins(self, make_agent):
        agent = make_agent(
            agent_id="solo", categories=["research"],
            performance={"research": 0.50}, dollars_per_1m_tokens=10.0,
        )
        task = {"category": "research", "description": "x"}
        result = route(task, [agent], cost_aware=True)
        assert result["agent_id"] == "solo"

    def test_agent_without_cost_data_raises(self, make_agent):
        agent = make_agent()
        del agent["cost"]
        task = {"category": "routine", "description": "x"}
        with pytest.raises(KeyError):
            route(task, [agent])

    def test_missing_task_category_defaults_to_routine(self, agents):
        task = {"description": "no category"}
        result = route(task, agents)
        assert "agent_id" in result

    def test_all_agents_below_threshold_fallback(self, make_agent):
        agents = [
            make_agent(
                agent_id="low1", categories=["routine"],
                performance={"routine": 0.50}, dollars_per_1m_tokens=0.10,
            ),
            make_agent(
                agent_id="low2", categories=["routine"],
                performance={"routine": 0.60}, dollars_per_1m_tokens=0.20,
            ),
        ]
        task = {"category": "routine", "description": "x"}
        config = RouterConfig(
            cost_aware=True,
            cost_tiers={"routine": {"performance_threshold": 0.80}},
        )
        result = route(task, agents, config=config)
        # Fallback to best performance when none meet threshold
        assert result["agent_id"] == "low2"

    def test_cost_aware_with_very_cheap_zero_cost_agent(self, make_agent):
        agents = [
            make_agent(
                agent_id="free", categories=["routine"],
                performance={"routine": 0.81}, dollars_per_1m_tokens=0.0,
            ),
            make_agent(
                agent_id="cheap", categories=["routine"],
                performance={"routine": 0.90}, dollars_per_1m_tokens=0.10,
            ),
        ]
        task = {"category": "routine", "description": "x"}
        result = route(task, agents, cost_aware=True)
        assert result["agent_id"] == "free"

    def test_composite_routing_considers_affinity(self, make_agent):
        """Non-cost-aware composite routing uses affinity as a tie-breaker."""
        agents = [
            make_agent(
                agent_id="general", categories=["routine"],
                performance={"research": 0.85}, dollars_per_1m_tokens=0.50,
            ),
            make_agent(
                agent_id="specialist", categories=["research"],
                performance={"research": 0.85}, dollars_per_1m_tokens=0.60,
            ),
        ]
        task = {"category": "research", "description": "x"}
        result = route(task, agents, cost_aware=False)
        # Composite: specialist gets affinity boost, so it wins
        assert result["agent_id"] == "specialist"
