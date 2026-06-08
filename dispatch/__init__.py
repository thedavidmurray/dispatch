"""Dispatch: zero-token load balancer with cost-aware model routing."""

from .core import *
from .core import _cli_main, __version__
from .scorer import Score, score_agent, compute_cost_score
from .router import route, RouterConfig
