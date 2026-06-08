# Dispatch

**The zero-token load balancer for AI agents.**

[![PyPI](https://img.shields.io/pypi/v/dispatch-ai)](https://pypi.org/project/dispatch-ai/)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)]()

Route tasks to AI agents instantly, with zero LLM calls. Dispatch scores agents by historical performance and category affinity, then gives you a routing context string you can inject straight into your coordinator prompt.

## Install

```bash
pip install dispatch-ai
```

## Quickstart

```bash
dispatch --init                        # generate sample agents.json
dispatch "Fix the auth bug"            # get routing context (the default)
dispatch "Fix the auth bug" --explain  # see full scoring breakdown
```

```python
from dispatch import Dispatch

d = Dispatch("agents.json")
print(d.context("Fix the auth bug"))   # injectable prompt string
result = d.route("Fix the auth bug")   # structured result object
print(result.best.agent)               # top-ranked agent name
```

## Cost-Aware Routing (new)

Dispatch now supports cost-aware model routing via the `scorer` and `router` modules.

```python
from dispatch import Score, score_agent, route, RouterConfig

config = RouterConfig(cost_weight=0.4)
result = route(agents, "research task", config=config)
print(result.best_agent)  # top-ranked agent by cost+performance
```

See `dispatch/scorer.py` and `dispatch/router.py` for the full API.
