"""
Tests for deterministic seeding: same seed → same outcome.
"""
import pytest
from holdem.config import GameConfig
from holdem.engine.transition import start_hand, apply_action
from holdem.engine.actions import call, check
from holdem.eval.match import run_match
from holdem.agents import RandomAgent


CONFIG = GameConfig(small_blind=1, big_blind=2, starting_stack=100)


def test_same_seed_same_hole_cards():
    s1 = start_hand(config=CONFIG, dealer_seat=0, seed=42)
    s2 = start_hand(config=CONFIG, dealer_seat=0, seed=42)
    assert s1.hole_cards[0] == s2.hole_cards[0]
    assert s1.hole_cards[1] == s2.hole_cards[1]


def test_same_seed_same_board():
    s1 = start_hand(config=CONFIG, dealer_seat=0, seed=42)
    s2 = start_hand(config=CONFIG, dealer_seat=0, seed=42)
    # Play identically: SB calls, BB checks, then check down to showdown
    for state in [s1, s2]:
        apply_action(state, call())
        apply_action(state, check())
        while not state.is_terminal:
            apply_action(state, check())
    assert s1.board == s2.board


def test_different_seeds_likely_differ():
    s1 = start_hand(config=CONFIG, dealer_seat=0, seed=1)
    s2 = start_hand(config=CONFIG, dealer_seat=0, seed=2)
    # With overwhelming probability, different seeds give different hole cards
    assert s1.hole_cards[0] != s2.hole_cards[0] or s1.hole_cards[1] != s2.hole_cards[1]


def test_match_deterministic():
    """Two runs of a match with same seed should produce identical chip totals."""
    a0a = RandomAgent(name="R0", seed=10)
    a1a = RandomAgent(name="R1", seed=20)
    a0b = RandomAgent(name="R0", seed=10)
    a1b = RandomAgent(name="R1", seed=20)

    r1 = run_match(a0a, a1a, n_hands=50, config=CONFIG, seed=99)
    r2 = run_match(a0b, a1b, n_hands=50, config=CONFIG, seed=99)

    assert r1.chips_won_0 == r2.chips_won_0
    assert r1.chips_won_1 == r2.chips_won_1
