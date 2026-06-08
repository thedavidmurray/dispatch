"""Shared fixtures for dispatch tests."""

import json
import pytest


@pytest.fixture
def agents():
    """Load agent profiles from agents.json."""
    with open("agents.json") as f:
        data = json.load(f)
    return data["agents"]


@pytest.fixture
def sample_task():
    """A sample task for routing tests."""
    return {
        "id": "task-001",
        "category": "research",
        "description": "Investigate vector database options",
    }


@pytest.fixture
def make_agent():
    """Factory for building agent dicts on the fly."""
    def _make(
        agent_id="test-agent",
        categories=None,
        performance=None,
        dollars_per_1m_tokens=1.0,
    ):
        return {
            "id": agent_id,
            "name": agent_id,
            "categories": categories if categories is not None else ["routine"],
            "performance": performance if performance is not None else {"routine": 0.80},
            "cost": {"dollars_per_1m_tokens": dollars_per_1m_tokens},
        }
    return _make
