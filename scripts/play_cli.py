#!/usr/bin/env python3
"""
play_cli.py -- Human vs Agent terminal session.

Usage:
    python scripts/play_cli.py [--agent TAG] [--hands 20] [--seed 42]

The human is seat 0 (starts on the button). Dealer alternates each hand.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from holdem.config import GameConfig
from holdem.agents import AGENT_REGISTRY
from holdem.agents.cfr_agent import CFRAgent
from holdem.cfr.strategy import CFRStrategy
from holdem.cli.prompts import choose_agent, choose_n_hands
from holdem.cli.session import run_session

_DEFAULT_CFR_MODEL = Path(__file__).parent.parent / "models" / "cfr_strategy.json"


def build_agent(agent_key: str):
    if agent_key == "cfr":
        if not _DEFAULT_CFR_MODEL.exists():
            print(f"CFR model not found at {_DEFAULT_CFR_MODEL}. Train it first:")
            print("  python scripts/train_cfr.py")
            sys.exit(1)
        strategy = CFRStrategy.load(_DEFAULT_CFR_MODEL)
        return CFRAgent(strategy=strategy, name="CFR")
    agent_cls = AGENT_REGISTRY[agent_key]
    try:
        return agent_cls(name=agent_key.upper())
    except TypeError as exc:
        if "seed" not in str(exc):
            raise
        return agent_cls()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play heads-up Hold'em against an agent")
    parser.add_argument("--agent", default=None, help=f"Agent key: {list(AGENT_REGISTRY)}")
    parser.add_argument("--hands", type=int, default=None, help="Number of hands")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--sb", type=int, default=1, help="Small blind size (chips)")
    parser.add_argument("--bb", type=int, default=2, help="Big blind size (chips)")
    parser.add_argument("--stack", type=int, default=200, help="Starting stack (chips)")
    args = parser.parse_args()

    config = GameConfig(
        small_blind=args.sb,
        big_blind=args.bb,
        starting_stack=args.stack,
    )

    agent_key = args.agent if args.agent else choose_agent()
    if agent_key not in AGENT_REGISTRY:
        print(f"Unknown agent: {agent_key!r}. Available: {list(AGENT_REGISTRY)}")
        sys.exit(1)

    n_hands = args.hands if args.hands else choose_n_hands()
    agent = build_agent(agent_key)

    run_session(
        agent=agent,
        n_hands=n_hands,
        config=config,
        seed=args.seed,
        save_histories=True,
    )


if __name__ == "__main__":
    main()
