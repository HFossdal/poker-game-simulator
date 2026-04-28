"""
Hand abstraction for CFR training.

Maps hole cards to discrete buckets used as information-set features.
Coarser abstraction = faster training, less precise strategy.

Preflop:  8 buckets (0 = best) based on a heuristic strength score.
Postflop: 5 equity buckets (0 = best) from a quick Monte Carlo estimate.

Bucket 0 is always the strongest (premium hands / high equity).
"""
from __future__ import annotations

from holdem.engine.cards import Card

PREFLOP_BUCKETS = 8
POSTFLOP_BUCKETS = 5

_POSTFLOP_EQUITY_SAMPLES = 5  # fast bucketing; precision matters less than iteration count

# Score thresholds (descending). A score >= threshold[i] -> bucket i.
_PREFLOP_THRESHOLDS = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30]


def preflop_bucket(hole_cards: list[Card]) -> int:
    """Map preflop hole cards to bucket [0, 7], where 0 is strongest."""
    r1, r2 = sorted([c.rank.value for c in hole_cards], reverse=True)
    suited = hole_cards[0].suit == hole_cards[1].suit
    score = _preflop_score(r1, r2, suited)
    for i, threshold in enumerate(_PREFLOP_THRESHOLDS):
        if score >= threshold:
            return i
    return 7


def postflop_bucket(hole_cards: list[Card], board: list[Card]) -> int:
    """Estimate equity via quick MC and bucket into [0, 4], where 0 is strongest."""
    if not board:
        return 2  # no board yet: assume 50% equity
    from holdem.agents.monte_carlo_equity import estimate_equity
    equity = estimate_equity(hole_cards, board, n_rollouts=_POSTFLOP_EQUITY_SAMPLES)
    if equity >= 0.80:
        return 0
    if equity >= 0.60:
        return 1
    if equity >= 0.40:
        return 2
    if equity >= 0.20:
        return 3
    return 4


def _preflop_score(r1: int, r2: int, suited: bool) -> float:
    """Heuristic hand strength in [0, 1]. Higher = stronger preflop hand.

    Pocket pairs score above 0.5. High-card hands are scored by rank sum,
    suitedness, and connectedness.
    """
    if r1 == r2:
        # Pocket pairs: 22 -> 0.571, AA -> 1.0
        return 0.5 + (r1 - 2) / 24.0
    base = (r1 * 2.0 + r2) / 45.0
    suited_bonus = 0.03 if suited else 0.0
    gap_penalty = (r1 - r2) * 0.004
    return min(1.0, max(0.0, base + suited_bonus - gap_penalty))
