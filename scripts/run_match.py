#!/usr/bin/env python3
"""
run_match.py - Run a match between two agents and save results.

Usage:
    python scripts/run_match.py [--agent0 tag] [--agent1 monte_carlo] [--hands 1000] [--seed 42]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from holdem.config import GameConfig
from holdem.agents import AGENT_REGISTRY
from holdem.agents.cfr_agent import CFRAgent
from holdem.cfr.strategy import CFRStrategy
from holdem.eval.match import run_match
from holdem.eval.reporting import match_report_with_ci
from holdem.utils.io import save_match_results

_DEFAULT_CFR_MODEL = Path(__file__).parent.parent / "models" / "cfr_strategy.json"


def build_agent(agent_key: str, seed: int | None):
    if agent_key == "cfr":
        if not _DEFAULT_CFR_MODEL.exists():
            print(f"CFR model not found at {_DEFAULT_CFR_MODEL}. Train it first:")
            print("  python scripts/train_cfr.py")
            sys.exit(1)
        strategy = CFRStrategy.load(_DEFAULT_CFR_MODEL)
        return CFRAgent(strategy=strategy, name="CFR", seed=seed)
    agent_cls = AGENT_REGISTRY[agent_key]
    try:
        return agent_cls(name=agent_key.upper(), seed=seed)
    except TypeError as exc:
        if "seed" not in str(exc):
            raise
        return agent_cls(name=agent_key.upper())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an agent-vs-agent match")
    parser.add_argument("--agent0", default="bayesian", help="Seat 0 agent key")
    parser.add_argument("--agent1", default="monte_carlo", help="Seat 1 agent key")
    parser.add_argument("--hands", type=int, default=1000, help="Number of hands")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--sb", type=int, default=1, help="Small blind")
    parser.add_argument("--bb", type=int, default=2, help="Big blind")
    parser.add_argument("--stack", type=int, default=200, help="Starting stack")
    args = parser.parse_args()

    config = GameConfig(args.sb, args.bb, args.stack)

    for key in [args.agent0, args.agent1]:
        if key not in AGENT_REGISTRY:
            print(f"Unknown agent: {key!r}. Available: {list(AGENT_REGISTRY)}")
            sys.exit(1)

    agent0 = build_agent(args.agent0, args.seed)
    agent1 = build_agent(args.agent1, (args.seed or 0) + 1 if args.seed is not None else None)

    print(f"Running {args.hands} hands: {agent0.name} vs {agent1.name}...")
    result = run_match(
        agent0=agent0,
        agent1=agent1,
        n_hands=args.hands,
        config=config,
        seed=args.seed,
        verbose=True,
    )

    print()
    print(match_report_with_ci(result))

    path = save_match_results(result.to_rows())
    print(f"\nResults saved to: {path}")


if __name__ == "__main__":
    main()
