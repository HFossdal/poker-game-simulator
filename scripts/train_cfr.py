"""
Train a CFR strategy and evaluate it against baseline agents.

This script:
  1. Runs vanilla CFR for a configurable number of iterations.
  2. Saves the trained strategy to models/cfr_strategy.json.
  3. Evaluates the CFR agent vs MonteCarloEquityAgent and RuleBasedHeuristicAgent.
  4. Reports bb/100 with 95% bootstrap confidence intervals.

Usage:
    python scripts/train_cfr.py
    python scripts/train_cfr.py --iterations 100000 --seed 42
    python scripts/train_cfr.py --eval-hands 5000

CFR theory note
---------------
Vanilla CFR converges to Nash equilibrium in the *abstracted* game.
The abstraction (8 preflop buckets, 5 postflop equity buckets, 3 actions)
means the resulting strategy is an approximation for the full game.
More iterations -> tighter Nash approximation for the abstract game.
Finer abstraction -> better approximation of the full game (but slower).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make sure the src layout is importable when run from the repo root.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from holdem.cfr.trainer import CFRTrainer
from holdem.cfr.strategy import CFRStrategy
from holdem.agents.cfr_agent import CFRAgent
from holdem.agents.monte_carlo_equity import MonteCarloEquityAgent
from holdem.agents.rule_based import RuleBasedHeuristicAgent
from holdem.agents.random_agent import RandomAgent
from holdem.eval.match import run_match
from holdem.eval.reporting import match_report_with_ci
from holdem.config import DEFAULT_CONFIG


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CFR strategy for heads-up Hold'em")
    p.add_argument("--iterations", type=int, default=50_000,
                   help="CFR training iterations (default: 50,000)")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed for reproducibility")
    p.add_argument("--eval-hands", type=int, default=2000,
                   help="Hands per evaluation matchup (default: 2,000)")
    p.add_argument("--output", type=str, default="models/cfr_strategy.json",
                   help="Where to save the trained strategy")
    p.add_argument("--load", type=str, default=None,
                   help="Skip training; load existing strategy from this path")
    return p.parse_args()


def train(args: argparse.Namespace) -> CFRStrategy:
    print(f"\n{'='*60}")
    print(f"CFR Training")
    print(f"{'='*60}")
    print(f"  Iterations : {args.iterations:,}")
    print(f"  Seed       : {args.seed}")
    print(f"  Output     : {args.output}")
    print()

    trainer = CFRTrainer(
        starting_stack=DEFAULT_CONFIG.starting_stack,
        big_blind=DEFAULT_CONFIG.big_blind,
    )

    t0 = time.time()
    trainer.train(n_iterations=args.iterations, seed=args.seed, log_interval=10_000)
    elapsed = time.time() - t0

    strategy = trainer.get_average_strategy()
    strategy.save(args.output)

    print(f"\n  Training complete in {elapsed:.1f}s")
    print(f"  {strategy.summary()}")
    print(f"  Strategy saved to: {args.output}")
    return strategy


def evaluate(strategy: CFRStrategy, args: argparse.Namespace) -> None:
    print(f"\n{'='*60}")
    print(f"Evaluation vs baseline agents  ({args.eval_hands:,} hands each)")
    print(f"{'='*60}")

    cfr = CFRAgent(strategy, name="CFR", seed=args.seed)
    opponents = [
        RandomAgent(name="Random"),
        MonteCarloEquityAgent(name="MonteCarlo", n_rollouts=200, seed=args.seed),
        RuleBasedHeuristicAgent(name="RuleBased"),
    ]

    for opp in opponents:
        cfr.reset()
        opp.reset()
        result = run_match(
            agent0=cfr,
            agent1=opp,
            n_hands=args.eval_hands,
            config=DEFAULT_CONFIG,
            seed=args.seed,
        )
        print()
        print(match_report_with_ci(result))
        print()


def main() -> None:
    args = parse_args()

    if args.load:
        print(f"Loading strategy from: {args.load}")
        strategy = CFRStrategy.load(args.load)
        print(strategy.summary())
    else:
        strategy = train(args)

    evaluate(strategy, args)


if __name__ == "__main__":
    main()
