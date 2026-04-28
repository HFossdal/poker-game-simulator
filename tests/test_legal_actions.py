"""
Tests for legal action generation.
"""
import pytest
from holdem.config import GameConfig
from holdem.engine.actions import ActionType, fold, check, call, bet, raise_to, all_in
from holdem.engine.transition import start_hand, apply_action
from holdem.engine.rules import legal_actions, call_amount


CONFIG = GameConfig(small_blind=1, big_blind=2, starting_stack=100)


def test_preflop_sb_can_fold():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    types = {a.action_type for a in legal_actions(state)}
    assert ActionType.FOLD in types


def test_preflop_sb_can_call():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    types = {a.action_type for a in legal_actions(state)}
    assert ActionType.CALL in types


def test_preflop_sb_cannot_check():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    types = {a.action_type for a in legal_actions(state)}
    assert ActionType.CHECK not in types


def test_preflop_sb_can_raise():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    types = {a.action_type for a in legal_actions(state)}
    assert ActionType.RAISE in types or ActionType.ALL_IN in types


def test_preflop_bb_can_check_after_call():
    """After SB calls, BB should have the option to check."""
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    # SB calls
    apply_action(state, call())
    # Now it's BB's turn (seat 1)
    assert state.acting_player == 1
    types = {a.action_type for a in legal_actions(state)}
    assert ActionType.CHECK in types


def test_no_raise_on_terminal_state():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, fold())
    assert state.is_terminal
    assert legal_actions(state) == []


def test_call_amount_correct():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    # SB has contributed 1, current bet is 2: call_amount = 1
    assert call_amount(state) == 1


def test_all_in_available():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    types = {a.action_type for a in legal_actions(state)}
    assert ActionType.ALL_IN in types


def test_bet_available_when_no_prior_bet():
    """After check-check, first actor on next street can bet."""
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    # SB calls preflop
    apply_action(state, call())
    # BB checks (takes option)
    apply_action(state, check())
    # Now on flop, non-dealer acts first
    from holdem.types import Street
    assert state.street == Street.FLOP
    types = {a.action_type for a in legal_actions(state)}
    assert ActionType.BET in types
    assert ActionType.CHECK in types
