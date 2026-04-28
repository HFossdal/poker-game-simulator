"""Tests for Deck: size, uniqueness, dealing, and determinism."""
import pytest
from holdem.engine.deck import Deck


def test_deck_has_52_cards():
    d = Deck()
    d.shuffle(seed=0)
    assert d.remaining == 52

def test_deck_all_unique():
    d = Deck()
    d.shuffle(seed=0)
    cards = d.deal_many(52)
    assert len(set(cards)) == 52

def test_deck_exhaustion():
    d = Deck()
    d.shuffle(seed=0)
    d.deal_many(52)
    with pytest.raises(RuntimeError):
        d.deal()

def test_deck_deal_many():
    d = Deck()
    d.shuffle(seed=0)
    cards = d.deal_many(5)
    assert len(cards) == 5
    assert d.remaining == 47

def test_deck_remaining_decrements():
    d = Deck()
    d.shuffle(seed=0)
    for i in range(10):
        d.deal()
    assert d.remaining == 42

def test_deck_deterministic():
    d1 = Deck()
    d1.shuffle(seed=99)
    d2 = Deck()
    d2.shuffle(seed=99)
    assert d1.deal_many(10) == d2.deal_many(10)

def test_deck_different_seeds_differ():
    d1 = Deck()
    d1.shuffle(seed=1)
    d2 = Deck()
    d2.shuffle(seed=2)
    # With overwhelming probability, different seeds produce different orders
    assert d1.deal_many(10) != d2.deal_many(10)

def test_deck_copy():
    d = Deck()
    d.shuffle(seed=7)
    d.deal_many(10)
    copy = d.copy()
    assert copy.remaining == d.remaining
    assert copy.undealt_cards == d.undealt_cards

def test_deck_unshuffled_raises():
    d = Deck()
    with pytest.raises(RuntimeError):
        d.deal()
