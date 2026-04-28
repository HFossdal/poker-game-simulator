"""Tests for Card, Rank, Suit primitives."""
import pytest
from holdem.engine.cards import Card, Rank, Suit


def test_card_str():
    c = Card(Rank.ACE, Suit.SPADES)
    assert str(c) == "As"

def test_card_str_ten():
    c = Card(Rank.TEN, Suit.HEARTS)
    assert str(c) == "Th"

def test_card_from_str():
    c = Card.from_str("Ah")
    assert c.rank == Rank.ACE
    assert c.suit == Suit.HEARTS

def test_card_from_str_ten():
    c = Card.from_str("Tc")
    assert c.rank == Rank.TEN
    assert c.suit == Suit.CLUBS

def test_card_from_str_two():
    c = Card.from_str("2s")
    assert c.rank == Rank.TWO
    assert c.suit == Suit.SPADES

def test_card_from_str_invalid():
    with pytest.raises(ValueError):
        Card.from_str("XX")

def test_card_equality():
    c1 = Card(Rank.KING, Suit.DIAMONDS)
    c2 = Card(Rank.KING, Suit.DIAMONDS)
    assert c1 == c2

def test_card_inequality():
    c1 = Card(Rank.KING, Suit.DIAMONDS)
    c2 = Card(Rank.KING, Suit.HEARTS)
    assert c1 != c2

def test_card_ordering():
    c_low  = Card(Rank.TWO, Suit.CLUBS)
    c_high = Card(Rank.ACE, Suit.SPADES)
    assert c_low < c_high

def test_card_hashable():
    cards = {Card(Rank.ACE, Suit.SPADES), Card(Rank.ACE, Suit.SPADES)}
    assert len(cards) == 1

def test_all_ranks_have_short():
    for r in Rank:
        assert len(r.short) == 1

def test_all_suits_have_symbol():
    for s in Suit:
        assert s.symbol in ("c", "d", "h", "s")
