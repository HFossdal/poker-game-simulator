#!/usr/bin/env python3
"""
run_tournament.py - Round-robin tournament among all (or selected) agents.

Usage:
    python scripts/run_tournament.py [--hands 500] [--seed 42]
    python scripts/run_tournament.py --agents tag lag rule_based monte_carlo
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from holdem.config import GameConfig
from holdem.agents import AGENT_REGISTRY
from holdem.agents.cfr_agent import CFRAgent
from holdem.cfr.strategy import CFRStrategy
from holdem.eval.tournament import run_tournament
from holdem.eval.reporting import tournament_report, matchup_matrix_report
from holdem.utils.io import save_tournament_results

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
    parser = argparse.ArgumentParser(description="Run a round-robin agent tournament")
    parser.add_argument(
        "--agents",
        nargs="+",
        default=None,
        help="Agent keys to include (default: all registered agents)",
    )
    parser.add_argument("--hands", type=int, default=500, help="Hands per matchup")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--sb", type=int, default=1, help="Small blind")
    parser.add_argument("--bb", type=int, default=2, help="Big blind")
    parser.add_argument("--stack", type=int, default=200, help="Starting stack")
    args = parser.parse_args()

    config = GameConfig(args.sb, args.bb, args.stack)

    keys = args.agents if args.agents else list(AGENT_REGISTRY.keys())
    for key in keys:
        if key not in AGENT_REGISTRY:
            print(f"Unknown agent: {key!r}. Available: {list(AGENT_REGISTRY)}")
            sys.exit(1)

    agents = [build_agent(key, args.seed + i if args.seed is not None else None) for i, key in enumerate(keys)]

    print(f"Tournament: {len(agents)} agents, {args.hands} hands/matchup\n")
    result = run_tournament(
        agents=agents,
        n_hands=args.hands,
        config=config,
        seed=args.seed,
        verbose=True,
    )

    print()
    print(tournament_report(result))
    print()
    print(matchup_matrix_report(result))

    all_rows: list[dict] = []
    for match_result in result.match_results:
        for row in match_result.to_rows():
            row["agent0"] = match_result.agent0_name
            row["agent1"] = match_result.agent1_name
            all_rows.append(row)

    if all_rows:
        path = save_tournament_results(all_rows)
        print(f"\nDetailed results saved to: {path}")


if __name__ == "__main__":
    main()
