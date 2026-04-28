"""
Counterfactual Regret Minimization (CFR) for abstracted heads-up Hold'em.

This module implements vanilla CFR on an abstracted game tree. The average
strategy (over all iterations) converges to an approximate Nash equilibrium.

Abstraction choices:
  - 3 abstract actions: FOLD, CHECK/CALL, BET/RAISE
  - Half-pot bet sizing, max 2 raises per street
  - 8 preflop hand-strength buckets
  - 5 postflop equity buckets (30-sample Monte Carlo)

The abstraction trades precision for tractability. The resulting strategy
is a reasonable approximation, not a full GTO solution.
"""
from holdem.cfr.trainer import CFRTrainer
from holdem.cfr.strategy import CFRStrategy

__all__ = ["CFRTrainer", "CFRStrategy"]
