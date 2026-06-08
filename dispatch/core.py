#!/usr/bin/env python3
"""
Dispatch: the zero-token load balancer for AI agents.

Routes tasks to the best-fit agent using historical performance data.
No LLM calls, no API keys, no external dependencies. Pure Python 3.8+.

Library usage:
    from dispatch import Dispatch
    d = Dispatch("agents.json")
    result = d.route("Fix the auth bug")
    context = d.context("Fix the auth bug")  # injectable prompt string

CLI usage:
    dispatch "Fix the auth bug"                    # routing context (default)
    dispatch "Fix the auth bug" --explain           # full scoring breakdown
    dispatch --init                                 # generate sample agents.json
    dispatch "Fix the auth bug" --json              # machine-readable output
    dispatch "Fix the auth bug" --top 5             # show top 5 candidates
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# Category detection
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "infrastructure": [
        "infra", "deploy", "server", "vps", "cron", "docker",
        "database", "migration", "config", "setup", "install",
        "monitoring", "health", "uptime", "restart",
    ],
    "feature": [
        "feature", "build", "create", "implement", "add",
        "new", "design", "prototype", "ship",
    ],
    "research": [
        "research", "investigate", "analyze", "review", "audit",
        "explore", "evaluate", "compare", "benchmark",
    ],
    "bug_fix": [
        "fix", "bug", "broken", "error", "crash", "fail",
        "regression", "patch", "hotfix", "repair",
    ],
    "documentation": [
        "doc", "document", "readme", "guide", "tutorial",
        "write up", "report", "summary", "notes",
    ],
    "security": [
        "security", "auth", "permission", "token", "key",
        "credential", "vulnerability", "audit",
    ],
    "integration": [
        "integration", "api", "webhook", "bridge", "sync",
        "connect", "pipeline", "import", "export",
    ],
    "content": [
        "content", "art", "specimen", "gallery", "catalog",
        "generate", "render", "plot", "svg",
    ],
}


def categorize(title: str, description: str = "") -> Dict[str, float]:
    """Categorize a task into weighted categories using keyword matching.

    Returns a dict of {category: weight} where weights sum to 1.0.
    Uses all matching categories (weighted by hit count) instead of
    winner-take-all, since 95% of tasks match multiple categories.

    Args:
        title: Task title.
        description: Optional task description for better matching.

    Returns:
        Dict mapping category names to normalized weights.
        Returns {"other": 1.0} if no keywords match.
    """
    text = f"{title} {description}".lower()
    raw_scores: Dict[str, int] = {}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > 0:
            raw_scores[cat] = score

    if not raw_scores:
        return {"other": 1.0}

    total = sum(raw_scores.values())
    return {cat: count / total for cat, count in raw_scores.items()}


def primary_category(title: str, description: str = "") -> str:
    """Return the single best-matching category for a task.

    Args:
        title: Task title.
        description: Optional task description.

    Returns:
        The category name with the highest keyword match count.
    """
    cats = categorize(title, description)
    return max(cats, key=cats.get)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

@dataclass
class AgentScore:
    """Scoring result for a single agent on a specific task."""
    agent: str
    score: float
    category: str
    breakdown: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"agent": self.agent, "score": self.score, "category": self.category}


def _validate_agent(agent: dict) -> dict:
    """Fill in missing fields with safe defaults.

    Handles agents.json entries that are missing optional fields,
    so partial data never causes a crash.
    """
    return {
        "name": agent.get("name", "unknown"),
        "success_rate": max(0.0, min(1.0, float(agent.get("success_rate", 0.0)))),
        "speed_score": max(0.0, float(agent.get("speed_score", 0.0))),
        "affinities": agent.get("affinities", []),
        "total_tasks": max(0, int(agent.get("total_tasks", 0))),
    }


def score_agent(
    agent: dict,
    category_weights: Dict[str, float],
    w_success: float = 0.2,
    w_affinity: float = 0.5,
    concentration_decay: float = 0.85,
) -> Tuple[float, Dict[str, float]]:
    """Score an agent against weighted categories.

    Fixes two known problems from the research phase:
    1. Concentration: agents with high affinity counts in popular categories
       always win. Fixed with logarithmic scaling + concentration decay.
    2. Multi-category signal loss: the old code picked one winner category.
       Now scores across all matched categories, weighted by relevance.

    Args:
        agent: Agent dict (will be validated/filled).
        category_weights: Output of categorize(), maps categories to weights.
        w_success: Weight for success rate component (0-1).
        w_affinity: Weight for category affinity component (0-1).
        concentration_decay: Decay factor for agents who dominate one category.
            Lower values penalize concentration more. Default 0.85.

    Returns:
        Tuple of (final_score, breakdown_dict).
    """
    agent = _validate_agent(agent)
    breakdown: Dict[str, float] = {}

    # Base: success rate contribution
    sr = agent["success_rate"]
    base = sr * w_success
    breakdown["success_rate"] = round(base, 4)

    # Affinity: weighted across all matching categories
    affinities = {a.get("category", ""): a.get("count", 0) for a in agent["affinities"]}
    total_affinity_tasks = sum(affinities.values())
    affinity_score = 0.0

    for cat, cat_weight in category_weights.items():
        count = affinities.get(cat, 0)
        if count > 0:
            # Log scaling: diminishing returns for high counts.
            # log2(1+20) ~ 4.4, log2(1+1) ~ 1.0
            raw = math.log2(1 + count) / math.log2(21)  # normalize to 0-1 range
            affinity_score += raw * cat_weight

    affinity_score *= w_affinity

    # Concentration penalty: if one category dominates the agent's history,
    # reduce score to prevent always recommending the same agent.
    if total_affinity_tasks > 0:
        max_share = max(affinities.values()) / total_affinity_tasks
        # max_share=1.0 (pure specialist) gets full penalty;
        # max_share=0.25 (balanced) gets almost none.
        if max_share > 0.5:
            penalty = (max_share - 0.5) * (1 - concentration_decay)
            affinity_score *= (1 - penalty)

    breakdown["affinity"] = round(affinity_score, 4)

    # Speed: tiebreaker only
    speed = agent["speed_score"]
    breakdown["speed"] = round(speed, 4)

    total = base + affinity_score + speed
    total = max(0.0, min(1.0, total))
    breakdown["total"] = round(total, 4)

    return round(total, 4), breakdown


# ---------------------------------------------------------------------------
# Main router
# ---------------------------------------------------------------------------

@dataclass
class RouteResult:
    """Result from routing a task to agents."""
    task: str
    category: str
    category_weights: Dict[str, float]
    rankings: List[AgentScore]

    @property
    def best(self) -> Optional[AgentScore]:
        """The top-ranked agent, or None if no agents available."""
        return self.rankings[0] if self.rankings else None

    def top(self, n: int = 3) -> List[AgentScore]:
        """Return the top N ranked agents."""
        return self.rankings[:n]

    def context_string(self, top_n: int = 3) -> str:
        """Generate a routing context string for injection into coordinator prompts.

        This is the primary output for multi-agent systems. Paste it into your
        coordinator's system prompt so it can make informed delegation decisions
        without any LLM scoring overhead.

        Args:
            top_n: Number of top agents to include.

        Returns:
            A multi-line string summarizing the routing recommendation.
        """
        if not self.rankings:
            return f"[Dispatch] No agents available for task: {self.task}"

        lines = [f"[Dispatch] Task: {self.task}"]
        lines.append(f"[Dispatch] Category: {self.category}")
        for i, r in enumerate(self.rankings[:top_n]):
            lines.append(
                f"  #{i+1} {r.agent} "
                f"(score: {r.score:.0%}, category fit: {r.category})"
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (JSON-safe)."""
        return {
            "task": self.task,
            "category": self.category,
            "rankings": [r.to_dict() for r in self.rankings],
        }


class Dispatch:
    """Zero-token task router for AI agent systems.

    Loads agent performance data from a JSON file and scores them
    against incoming tasks using keyword categorization and historical
    affinity data. No LLM calls, no network requests.

    Example:
        >>> d = Dispatch("agents.json")
        >>> result = d.route("Fix the auth bug")
        >>> print(result.best.agent)
        'security-specialist'
        >>> print(result.context_string())
        [Dispatch] Task: Fix the auth bug
        [Dispatch] Category: security
          #1 security-specialist (score: 72%, category fit: security)
          #2 general-ops (score: 45%, category fit: security)
    """

    def __init__(
        self,
        agents_path: Optional[str] = None,
        agents: Optional[List[dict]] = None,
        w_success: float = 0.2,
        w_affinity: float = 0.5,
    ):
        """Initialize the router.

        Provide either agents_path (path to a JSON file) or agents
        (a list of agent dicts). If both are given, agents_path wins.

        Args:
            agents_path: Path to agents.json file.
            agents: List of agent dicts (alternative to file).
            w_success: Weight for success rate (default 0.2, from grid search).
            w_affinity: Weight for category affinity (default 0.5, from grid search).

        Raises:
            FileNotFoundError: If agents_path does not exist.
            ValueError: If neither agents_path nor agents is provided,
                or if agents list is empty.
        """
        if agents_path is not None:
            p = Path(agents_path)
            if not p.exists():
                raise FileNotFoundError(
                    f"Agents file not found: {agents_path}\n"
                    f"Create one with: dispatch --init"
                )
            try:
                self._agents: List[dict] = json.loads(p.read_text())
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON in {agents_path}: {e}\n"
                    f"Run 'dispatch --init' to generate a valid example file."
                )
        elif agents is not None:
            self._agents = list(agents)
        else:
            raise ValueError(
                "Provide either agents_path or agents.\n"
                "Example: Dispatch('agents.json') or Dispatch(agents=[...])"
            )

        if not self._agents:
            raise ValueError(
                "No agents found. Your agents.json file is empty.\n"
                "Run 'dispatch --init' to generate sample data."
            )

        self._w_success = w_success
        self._w_affinity = w_affinity

    @property
    def agent_count(self) -> int:
        """Number of loaded agents."""
        return len(self._agents)

    def route(
        self,
        task: str,
        description: str = "",
        exclude: Optional[Sequence[str]] = None,
        top_n: Optional[int] = None,
    ) -> RouteResult:
        """Route a task to the best-fit agent(s).

        Args:
            task: Task title (the primary signal for categorization).
            description: Optional longer description for better matching.
            exclude: Agent names to skip.
            top_n: Max agents to return. None returns all, ranked.

        Returns:
            RouteResult with ranked agents and routing context.

        Raises:
            ValueError: If task is empty.
        """
        if not task or not task.strip():
            raise ValueError(
                "Task title cannot be empty. Provide a short description of the work.\n"
                "Example: d.route('Fix the authentication timeout bug')"
            )

        exclude_set = set(exclude or [])
        cat_weights = categorize(task, description)
        cat_primary = max(cat_weights, key=cat_weights.get)  # type: ignore[arg-type]

        scored: List[AgentScore] = []
        for agent in self._agents:
            name = agent.get("name", "")
            if name in exclude_set:
                continue
            s, breakdown = score_agent(
                agent, cat_weights,
                w_success=self._w_success,
                w_affinity=self._w_affinity,
            )
            scored.append(AgentScore(
                agent=name,
                score=s,
                category=cat_primary,
                breakdown=breakdown,
            ))

        scored.sort(key=lambda x: -x.score)

        if top_n is not None:
            scored = scored[:top_n]

        return RouteResult(
            task=task,
            category=cat_primary,
            category_weights=cat_weights,
            rankings=scored,
        )

    def context(self, task: str, description: str = "", top_n: int = 3) -> str:
        """Generate an injectable routing context string.

        This is the killer feature. Paste the output into your coordinator
        agent's prompt so it can delegate tasks without spending tokens on
        scoring or evaluation.

        Args:
            task: Task title.
            description: Optional description.
            top_n: Number of agents to include in the context.

        Returns:
            Multi-line routing context string.
        """
        result = self.route(task, description)
        return result.context_string(top_n=top_n)

    def explain(self, task: str, description: str = "") -> str:
        """Show the full scoring breakdown for a task.

        Useful for debugging routing decisions and understanding
        why a particular agent was (or was not) recommended.

        Args:
            task: Task title.
            description: Optional description.

        Returns:
            Detailed multi-line explanation string.
        """
        result = self.route(task, description)
        lines = [f"Task: {task}"]
        if description:
            lines.append(f"Description: {description}")

        lines.append(f"Primary category: {result.category}")
        lines.append(f"Category weights: {_fmt_weights(result.category_weights)}")
        lines.append("")
        lines.append(f"{'Agent':<20} {'Score':>7}  {'Success':>8}  {'Affinity':>9}  {'Speed':>6}")
        lines.append("-" * 60)
        for r in result.rankings:
            b = r.breakdown
            lines.append(
                f"{r.agent:<20} {r.score:>6.1%}  "
                f"{b.get('success_rate', 0):>8.4f}  "
                f"{b.get('affinity', 0):>9.4f}  "
                f"{b.get('speed', 0):>6.4f}"
            )
        return "\n".join(lines)


def _fmt_weights(weights: Dict[str, float]) -> str:
    """Format category weights for display."""
    parts = [f"{cat}: {w:.0%}" for cat, w in sorted(weights.items(), key=lambda x: -x[1])]
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Sample data for --init
# ---------------------------------------------------------------------------

SAMPLE_AGENTS = [
    {
        "name": "frontend-dev",
        "success_rate": 0.85,
        "total_tasks": 42,
        "speed_score": 0.12,
        "affinities": [
            {"category": "feature", "count": 25},
            {"category": "bug_fix", "count": 10},
            {"category": "documentation", "count": 4},
            {"category": "integration", "count": 3},
        ],
    },
    {
        "name": "infra-ops",
        "success_rate": 0.92,
        "total_tasks": 38,
        "speed_score": 0.14,
        "affinities": [
            {"category": "infrastructure", "count": 20},
            {"category": "security", "count": 8},
            {"category": "bug_fix", "count": 5},
            {"category": "integration", "count": 5},
        ],
    },
    {
        "name": "research-analyst",
        "success_rate": 0.78,
        "total_tasks": 31,
        "speed_score": 0.10,
        "affinities": [
            {"category": "research", "count": 18},
            {"category": "documentation", "count": 7},
            {"category": "security", "count": 4},
            {"category": "feature", "count": 2},
        ],
    },
    {
        "name": "security-specialist",
        "success_rate": 0.95,
        "total_tasks": 20,
        "speed_score": 0.11,
        "affinities": [
            {"category": "security", "count": 12},
            {"category": "infrastructure", "count": 4},
            {"category": "bug_fix", "count": 3},
            {"category": "research", "count": 1},
        ],
    },
    {
        "name": "docs-writer",
        "success_rate": 0.88,
        "total_tasks": 25,
        "speed_score": 0.13,
        "affinities": [
            {"category": "documentation", "count": 15},
            {"category": "content", "count": 5},
            {"category": "research", "count": 3},
            {"category": "feature", "count": 2},
        ],
    },
    {
        "name": "general-ops",
        "success_rate": 0.70,
        "total_tasks": 60,
        "speed_score": 0.14,
        "affinities": [
            {"category": "feature", "count": 15},
            {"category": "infrastructure", "count": 12},
            {"category": "bug_fix", "count": 10},
            {"category": "documentation", "count": 8},
            {"category": "research", "count": 7},
            {"category": "security", "count": 4},
            {"category": "integration", "count": 3},
            {"category": "content", "count": 1},
        ],
    },
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _try_rich_print(text: str) -> None:
    """Print with Rich formatting if available, plain text otherwise."""
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.text import Text
        console = Console()
        console.print(Panel(text, title="[bold cyan]Dispatch[/]", border_style="cyan"))
    except ImportError:
        print(text)


def _cli_output_context(d: Dispatch, task: str, desc: str, top_n: int) -> None:
    """Default CLI output: routing context string."""
    ctx = d.context(task, desc, top_n=top_n)
    _try_rich_print(ctx)


def _cli_output_explain(d: Dispatch, task: str, desc: str) -> None:
    """Verbose CLI output: full scoring breakdown."""
    explanation = d.explain(task, desc)
    _try_rich_print(explanation)


def _cli_output_json(d: Dispatch, task: str, desc: str, top_n: int) -> None:
    """Machine-readable JSON output."""
    result = d.route(task, desc, top_n=top_n)
    print(json.dumps(result.to_dict(), indent=2))


def _cli_init(path: str = "agents.json") -> None:
    """Generate a sample agents.json file."""
    p = Path(path)
    if p.exists():
        print(f"Error: {path} already exists. Remove it first or choose a different name.")
        sys.exit(1)
    p.write_text(json.dumps(SAMPLE_AGENTS, indent=2) + "\n")
    print(f"Created {path} with {len(SAMPLE_AGENTS)} sample agents.")
    print(f"Edit it with your own agent data, then run:")
    print(f"  dispatch \"Your task here\"")


def _find_agents_file() -> Optional[str]:
    """Look for agents.json in common locations."""
    candidates = [
        Path("agents.json"),
        Path("dispatch-agents.json"),
        Path.home() / ".dispatch" / "agents.json",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).
    """
    args = argv if argv is not None else sys.argv[1:]

    # Handle --init
    if "--init" in args:
        init_path = "agents.json"
        if "--init" in args:
            idx = args.index("--init")
            if idx + 1 < len(args) and not args[idx + 1].startswith("-"):
                init_path = args[idx + 1]
        _cli_init(init_path)
        return

    # Handle --version
    if "--version" in args or "-v" in args:
        print(f"dispatch {__version__}")
        return

    # Handle --help or no args
    if "--help" in args or "-h" in args or not args:
        print(__doc__ or "")
        return

    # Parse flags
    explain = "--explain" in args
    json_mode = "--json" in args
    top_n = 3

    if "--top" in args:
        idx = args.index("--top")
        if idx + 1 < len(args):
            try:
                top_n = int(args[idx + 1])
            except ValueError:
                print(f"Error: --top requires an integer, got '{args[idx + 1]}'")
                sys.exit(1)

    agents_path = None
    if "--agents" in args:
        idx = args.index("--agents")
        if idx + 1 < len(args):
            agents_path = args[idx + 1]

    # Collect positional args (skip flags and their values)
    skip_next = False
    positional = []
    flag_args = {"--explain", "--json", "--top", "--agents", "-v", "--version", "-h", "--help"}
    value_flags = {"--top", "--agents"}
    for i, a in enumerate(args):
        if skip_next:
            skip_next = False
            continue
        if a in flag_args:
            if a in value_flags:
                skip_next = True
            continue
        positional.append(a)

    if not positional:
        print("Error: no task provided.")
        print("Usage: dispatch \"Fix the auth bug\"")
        print("Run 'dispatch --help' for full usage.")
        sys.exit(1)

    task = positional[0]
    desc = " ".join(positional[1:]) if len(positional) > 1 else ""

    # Find agents file
    if agents_path is None:
        agents_path = _find_agents_file()
    if agents_path is None:
        print("Error: no agents.json found.")
        print("Create one with: dispatch --init")
        print("Or specify a path: dispatch --agents /path/to/agents.json \"task\"")
        sys.exit(1)

    try:
        d = Dispatch(agents_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        sys.exit(1)

    if explain:
        _cli_output_explain(d, task, desc)
    elif json_mode:
        _cli_output_json(d, task, desc, top_n)
    else:
        _cli_output_context(d, task, desc, top_n)


def _cli_main():
    """Entry point for pip-installed `dispatch` command."""
    main()


if __name__ == "__main__":
    main()
