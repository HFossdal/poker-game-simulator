"""
Texas Hold'em hand evaluator.

Evaluates the best 5-card hand from 5-7 cards by enumerating all
C(n, 5) combinations (21 max for 7 cards) and scoring each.

Design choice: readable over fast. Correct O(21) evaluation per call
is sufficient for this project's simulation speeds.

Hand ranking (high to low):
  8 -- Straight Flush
  7 -- Four of a Kind
  6 -- Full House
  5 -- Flush
  4 -- Straight
  3 -- Three of a Kind
  2 -- Two Pair
  1 -- One Pair
  0 -- High Card

Scores are tuples: (category, tiebreaker_1, tiebreaker_2, ...).
Tuples compare lexicographically, so higher is better.
"""
from __future__ import annotations
from collections import Counter
from itertools import combinations
from typing import Sequence

from holdem.engine.cards import Card

# Category constants
HIGH_CARD       = 0
ONE_PAIR        = 1
TWO_PAIR        = 2
THREE_OF_A_KIND = 3
STRAIGHT        = 4
FLUSH           = 5
FULL_HOUSE      = 6
FOUR_OF_A_KIND  = 7
STRAIGHT_FLUSH  = 8

CATEGORY_NAMES: dict[int, str] = {
    HIGH_CARD:       "High Card",
    ONE_PAIR:        "One Pair",
    TWO_PAIR:        "Two Pair",
    THREE_OF_A_KIND: "Three of a Kind",
    STRAIGHT:        "Straight",
    FLUSH:           "Flush",
    FULL_HOUSE:      "Full House",
    FOUR_OF_A_KIND:  "Four of a Kind",
    STRAIGHT_FLUSH:  "Straight Flush",
}


def _score_five(cards: tuple[Card, ...]) -> tuple[int, ...]:
    """Score a 5-card hand. Returns a tuple -- higher is better."""
    assert len(cards) == 5

    ranks = sorted([c.rank.value for c in cards], reverse=True)
    suits = [c.suit.value for c in cards]

    is_flush = len(set(suits)) == 1

    # Detect straight (including wheel A-2-3-4-5)
    is_straight = False
    straight_high = 0
    if len(set(ranks)) == 5 and ranks[0] - ranks[4] == 4:
        is_straight = True
        straight_high = ranks[0]
    elif set(ranks) == {14, 2, 3, 4, 5}:
        is_straight = True
        straight_high = 5  # wheel: 5-high straight

    if is_straight and is_flush:
        return (STRAIGHT_FLUSH, straight_high)

    # Count rank frequencies, sorted: most common first, then by rank value
    freq = Counter(ranks)
    counts = sorted(freq.items(), key=lambda x: (x[1], x[0]), reverse=True)
    freq_ranks = [r for r, _ in counts]
    freq_counts = [c for _, c in counts]

    if freq_counts[0] == 4:
        return (FOUR_OF_A_KIND, freq_ranks[0], freq_ranks[1])

    if freq_counts[0] == 3 and freq_counts[1] == 2:
        return (FULL_HOUSE, freq_ranks[0], freq_ranks[1])

    if is_flush:
        return (FLUSH, *ranks)

    if is_straight:
        return (STRAIGHT, straight_high)

    if freq_counts[0] == 3:
        return (THREE_OF_A_KIND, freq_ranks[0], freq_ranks[1], freq_ranks[2])

    if freq_counts[0] == 2 and freq_counts[1] == 2:
        pair1 = max(freq_ranks[0], freq_ranks[1])
        pair2 = min(freq_ranks[0], freq_ranks[1])
        kicker = freq_ranks[2]
        return (TWO_PAIR, pair1, pair2, kicker)

    if freq_counts[0] == 2:
        # One pair: pair rank, then kickers descending
        return (ONE_PAIR, freq_ranks[0], freq_ranks[1], freq_ranks[2], freq_ranks[3])

    return (HIGH_CARD, *ranks)


def best_hand(cards: Sequence[Card]) -> tuple[tuple[int, ...], list[Card]]:
    """Find the best 5-card hand from 5-7 cards.

    Returns:
        (score_tuple, best_5_cards)
        Score tuples compare directly: higher is better.
    """
    n = len(cards)
    if n < 5:
        raise ValueError(f"Need at least 5 cards, got {n}")

    best_score: tuple[int, ...] | None = None
    best_five: list[Card] = []

    for combo in combinations(cards, 5):
        score = _score_five(combo)
        if best_score is None or score > best_score:
            best_score = score
            best_five = list(combo)

    assert best_score is not None
    return best_score, best_five


def hand_category(score: tuple[int, ...]) -> str:
    """Human-readable name for a hand score."""
    cat = score[0]
    if cat == STRAIGHT_FLUSH and len(score) > 1 and score[1] == 14:
        return "Royal Flush"
    return CATEGORY_NAMES.get(cat, "Unknown")


def compare_hands(
    cards_a: Sequence[Card], cards_b: Sequence[Card]
) -> int:
    """Compare two hands using all available cards (5-7 each).

    Returns:
        1  if a wins
        -1 if b wins
        0  if tie
    """
    score_a, _ = best_hand(cards_a)
    score_b, _ = best_hand(cards_b)
    if score_a > score_b:
        return 1
    if score_a < score_b:
        return -1
    return 0
