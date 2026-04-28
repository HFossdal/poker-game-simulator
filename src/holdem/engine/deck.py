"""
Standard 52-card deck with deterministic shuffle support.
"""
from __future__ import annotations
import random
from typing import Optional

from holdem.engine.cards import Card, Rank, Suit


class Deck:
    """A shuffled 52-card deck that deals cards sequentially."""

    def __init__(self) -> None:
        self._cards: list[Card] = [
            Card(rank=r, suit=s)
            for s in Suit
            for r in Rank
        ]
        self._pos: int = 52  # before shuffle, deck is "unshuffled" / exhausted

    def shuffle(self, seed: Optional[int] = None) -> None:
        """Shuffle the full deck. Must be called before dealing."""
        rng = random.Random(seed)
        rng.shuffle(self._cards)
        self._pos = 0

    def deal(self) -> Card:
        """Deal one card from the top."""
        if self._pos >= len(self._cards):
            raise RuntimeError("Deck is exhausted -- call shuffle() first")
        card = self._cards[self._pos]
        self._pos += 1
        return card

    def deal_many(self, n: int) -> list[Card]:
        """Deal n cards."""
        return [self.deal() for _ in range(n)]

    @property
    def remaining(self) -> int:
        """Number of cards left to deal."""
        return len(self._cards) - self._pos

    @property
    def dealt_cards(self) -> list[Card]:
        return list(self._cards[: self._pos])

    @property
    def undealt_cards(self) -> list[Card]:
        return list(self._cards[self._pos :])

    def copy(self) -> "Deck":
        """Return a deck with the same remaining cards (for Monte Carlo rollouts)."""
        d = Deck()
        d._cards = list(self._cards)
        d._pos = self._pos
        return d
