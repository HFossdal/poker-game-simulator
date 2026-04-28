"""
Tests for betting round progression and street transitions.
"""
import pytest
from holdem.config import GameConfig
from holdem.engine.actions import fold, check, call, bet, raise_to, all_in, ActionType
from holdem.engine.transition import start_hand, apply_action
from holdem.types import Street


CONFIG = GameConfig(small_blind=1, big_blind=2, starting_stack=100)


def test_fold_terminates_hand():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, fold())
    assert state.is_terminal


def test_fold_awards_pot_to_opponent():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    # SB (seat 0) folds — BB (seat 1) should win 3 chips (SB+BB posted)
    apply_action(state, fold())
    assert state.winner == 1
    assert state.stacks[1] == 101  # started 98 + 3 pot


def test_check_check_advances_to_flop():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, call())   # SB calls
    apply_action(state, check())  # BB checks (option)
    assert state.street == Street.FLOP
    assert len(state.board) == 3


def test_flop_dealt_after_preflop():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, call())
    apply_action(state, check())
    assert len(state.board) == 3
    # All 3 flop cards must be unique and not in hole cards
    hole = set(state.hole_cards[0] + state.hole_cards[1])
    for c in state.board:
        assert c not in hole


def test_turn_dealt_after_flop():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, call())
    apply_action(state, check())
    # Flop: both check
    apply_action(state, check())  # non-dealer acts first postflop
    apply_action(state, check())
    assert state.street == Street.TURN
    assert len(state.board) == 4


def test_river_dealt_after_turn():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, call())
    apply_action(state, check())  # end preflop
    apply_action(state, check())  # flop check
    apply_action(state, check())
    apply_action(state, check())  # turn check
    apply_action(state, check())
    assert state.street == Street.RIVER
    assert len(state.board) == 5


def test_river_showdown():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, call())
    apply_action(state, check())
    apply_action(state, check())
    apply_action(state, check())
    apply_action(state, check())
    apply_action(state, check())
    apply_action(state, check())  # river check
    apply_action(state, check())
    assert state.is_terminal
    assert len(state.board) == 5


def test_bet_and_call_advances_street():
    from holdem.engine.rules import legal_actions as get_legal
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, call())
    apply_action(state, check())  # end preflop
    # Flop: non-dealer bets, dealer calls
    actions = [a for a in get_legal(state) if a.action_type == ActionType.BET]
    assert actions, "Should be able to bet on flop"
    apply_action(state, actions[0])   # bet
    apply_action(state, call())       # call
    assert state.street == Street.TURN


def test_postflop_acting_order():
    """On postflop, non-dealer (BB, seat 1) acts first when dealer is seat 0."""
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, call())
    apply_action(state, check())  # end preflop
    # Postflop: non-dealer (seat 1) should act first
    assert state.acting_player == 1  # BB = non-dealer acts first postflop


def test_street_contributions_reset_each_street():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, call())
    apply_action(state, check())
    # After moving to flop, street contributions should be 0
    assert state.street_contributions == [0, 0]
    assert state.pot > 0  # previous street chips are in pot


def test_raise_and_call():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    # SB raises to 8
    apply_action(state, raise_to(8))
    # BB calls
    apply_action(state, call())
    assert state.street == Street.FLOP
    assert state.pot == 16
