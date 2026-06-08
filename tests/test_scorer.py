"""Unit tests for cost-aware scoring in dispatch.scorer."""

import pytest
from dispatch.scorer import Score, score_agent, compute_cost_score


class TestScoreDataclass:
    def test_score_immutability_fields(self):
        s = Score(performance=0.9, affinity=0.8, cost=0.5, composite=0.75)
        assert s.performance == 0.9
        assert s.affinity == 0.8
        assert s.cost == 0.5
        assert s.composite == 0.75


class TestCostScoreComputation:
    def test_cost_score_inverts_dollars_per_1m(self):
        """Lower dollars_per_1m should yield higher cost_score."""
        cheap = compute_cost_score(0.50)
        expensive = compute_cost_score(5.00)
        assert cheap > expensive
        assert cheap == pytest.approx(0.90, abs=0.01)
        assert expensive == pytest.approx(0.10, abs=0.01)

    def test_cost_score_zero_cost(self):
        """Zero cost should yield max cost_score (1.0)."""
        assert compute_cost_score(0.0) == pytest.approx(1.0, abs=0.01)

    def test_cost_score_very_high_cost(self):
        """Very high cost should still yield a small positive score."""
        score = compute_cost_score(1000.0)
        assert 0.0 < score < 0.1

    def test_cost_score_bounds(self):
        """Cost score should always be in [0, 1]."""
        assert 0.0 <= compute_cost_score(0.0) <= 1.0
        assert 0.0 <= compute_cost_score(1.0) <= 1.0
        assert 0.0 <= compute_cost_score(10.0) <= 1.0


class TestScoreAgent:
    def test_score_agent_returns_score_object(self, make_agent):
        agent = make_agent(
            agent_id="a1",
            categories=["research"],
            performance={"research": 0.85},
            dollars_per_1m_tokens=2.0,
        )
        score = score_agent(agent, task_category="research")
        assert isinstance(score, Score)
        assert 0.0 <= score.performance <= 1.0
        assert 0.0 <= score.affinity <= 1.0
        assert 0.0 <= score.cost <= 1.0
        assert 0.0 <= score.composite <= 1.0

    def test_affinity_boost_when_agent_has_category(self, make_agent):
        agent = make_agent(
            categories=["research"],
            performance={"research": 0.80},
        )
        score = score_agent(agent, task_category="research")
        assert score.affinity > 0.5

    def test_affinity_penalty_when_agent_lacks_category(self, make_agent):
        agent = make_agent(
            categories=["routine"],
            performance={"research": 0.80},
        )
        score = score_agent(agent, task_category="research")
        assert score.affinity < 0.5

    def test_composite_score_weighting_default(self, make_agent):
        """Default weights: performance=0.5, affinity=0.3, cost=0.2"""
        agent = make_agent(
            performance={"research": 1.0},
            dollars_per_1m_tokens=0.0,
        )
        score = score_agent(agent, task_category="research")
        expected = 1.0 * 0.5 + score.affinity * 0.3 + 1.0 * 0.2
        assert score.composite == pytest.approx(expected, abs=0.01)

    def test_custom_weights_override_composite(self, make_agent):
        agent = make_agent(
            performance={"routine": 0.80},
            dollars_per_1m_tokens=1.0,
        )
        score = score_agent(
            agent,
            task_category="routine",
            weights={"performance": 0.0, "affinity": 0.0, "cost": 1.0},
        )
        assert score.composite == pytest.approx(score.cost, abs=0.01)

    def test_missing_task_category_defaults_to_routine(self, make_agent):
        agent = make_agent(
            categories=["routine"],
            performance={"routine": 0.70},
        )
        score = score_agent(agent, task_category="nonexistent")
        assert score.performance == 0.70

    def test_missing_performance_defaults_to_zero(self, make_agent):
        agent = make_agent(categories=["routine"], performance={})
        score = score_agent(agent, task_category="routine")
        assert score.performance == 0.0

    def test_zero_weights_normalized(self, make_agent):
        agent = make_agent(performance={"routine": 0.80})
        score = score_agent(
            agent,
            task_category="routine",
            weights={"performance": 0.0, "affinity": 0.0, "cost": 0.0},
        )
        assert score.composite == 0.0


class TestScoreAgentErrorHandling:
    def test_missing_cost_raises_descriptive_keyerror(self, make_agent):
        """score_agent should raise a descriptive KeyError when cost is missing."""
        agent = make_agent()
        del agent["cost"]
        with pytest.raises(KeyError, match="cost.dollars_per_1m_tokens"):
            score_agent(agent, task_category="routine")

    def test_missing_dollars_per_1m_tokens_raises_descriptive_keyerror(self, make_agent):
        """score_agent should raise a descriptive KeyError when dollars_per_1m_tokens is missing."""
        agent = make_agent()
        del agent["cost"]["dollars_per_1m_tokens"]
        with pytest.raises(KeyError, match="cost.dollars_per_1m_tokens"):
            score_agent(agent, task_category="routine")

    def test_none_cost_raises_descriptive_keyerror(self, make_agent):
        """score_agent should raise a descriptive KeyError when cost is None."""
        agent = make_agent()
        agent["cost"] = None
        with pytest.raises(KeyError, match="cost.dollars_per_1m_tokens"):
            score_agent(agent, task_category="routine")


class TestCostAwareScoring:
    def test_cost_aware_flag_increases_cost_weight(self, make_agent):
        """When cost_aware=True, composite should be more sensitive to cost."""
        agent = make_agent(
            performance={"routine": 0.90},
            dollars_per_1m_tokens=0.50,
        )
        score_off = score_agent(agent, task_category="routine", cost_aware=False)
        score_on = score_agent(agent, task_category="routine", cost_aware=True)
        # cost_aware bumps cost weight; for cheap agent, score_on should be >= score_off
        assert score_on.composite >= score_off.composite

    def test_cost_aware_flag_penalizes_expensive_agent(self, make_agent):
        expensive = make_agent(
            performance={"routine": 0.90},
            dollars_per_1m_tokens=10.0,
        )
        score_off = score_agent(expensive, task_category="routine", cost_aware=False)
        score_on = score_agent(expensive, task_category="routine", cost_aware=True)
        assert score_on.composite <= score_off.composite
