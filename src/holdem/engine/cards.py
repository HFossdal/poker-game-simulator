"""
Card primitives: Rank, Suit, Card.

Cards are immutable value objects identified by rank and suit.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum


class Rank(IntEnum):
    TWO   = 2
    THREE = 3
    FOUR  = 4
    FIVE  = 5
    SIX   = 6
    SEVEN = 7
    EIGHT = 8
    NINE  = 9
    TEN   = 10
    JACK  = 11
    QUEEN = 12
    KING  = 13
    ACE   = 14

    @property
    def short(self) -> str:
        """Single-character representation."""
        if self.value <= 9:
            return str(self.value)
        return {10: "T", 11: "J", 12: "Q", 13: "K", 14: "A"}[self.value]


class Suit(IntEnum):
    CLUBS    = 0
    DIAMONDS = 1
    HEARTS   = 2
    SPADES   = 3

    @property
    def symbol(self) -> str:
        return {0: "c", 1: "d", 2: "h", 3: "s"}[self.value]


@dataclass(frozen=True, order=True)
class Card:
    """An immutable playing card."""
    rank: Rank
    suit: Suit

    def __str__(self) -> str:
        return f"{self.rank.short}{self.suit.symbol}"

    def __repr__(self) -> str:
        return f"Card({self.rank.name}, {self.suit.name})"

    @classmethod
    def from_str(cls, s: str) -> Card:
        """Parse a card from a two-character string, e.g. 'Ah', 'Tc', '2s'."""
        rank_map = {
            "2": Rank.TWO,   "3": Rank.THREE, "4": Rank.FOUR,
            "5": Rank.FIVE,  "6": Rank.SIX,   "7": Rank.SEVEN,
            "8": Rank.EIGHT, "9": Rank.NINE,  "T": Rank.TEN,
            "J": Rank.JACK,  "Q": Rank.QUEEN, "K": Rank.KING,
            "A": Rank.ACE,
        }
        suit_map = {
            "c": Suit.CLUBS, "d": Suit.DIAMONDS,
            "h": Suit.HEARTS, "s": Suit.SPADES,
        }
        if len(s) != 2:
            raise ValueError(f"Card string must be 2 characters, got {s!r}")
        r = rank_map.get(s[0].upper())
        su = suit_map.get(s[1].lower())
        if r is None or su is None:
            raise ValueError(f"Invalid card string: {s!r}")
        return cls(rank=r, suit=su)
