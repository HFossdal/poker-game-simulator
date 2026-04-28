"""
Tests for heads-up blind posting and positional rules.

Heads-up rules:
  - dealer_seat == small blind == button
  - non-dealer == big blind
  - Preflop: SB (dealer) acts first
  - Postflop: non-dealer (BB) acts first
"""
import pytest
from holdem.config import GameConfig
from holdem.engine.transition import start_hand
from holdem.types import Street


CONFIG = GameConfig(small_blind=1, big_blind=2, starting_stack=100)


def test_blinds_posted():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    # SB (seat 0) posts 1, BB (seat 1) posts 2
    assert state.street_contributions[0] == 1
    assert state.street_contributions[1] == 2


def test_stacks_after_blinds():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    assert state.stacks[0] == 99   # 100 - 1 (SB)
    assert state.stacks[1] == 98   # 100 - 2 (BB)


def test_preflop_sb_acts_first():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    assert state.street == Street.PREFLOP
    assert state.acting_player == 0  # SB/dealer acts first preflop


def test_preflop_sb_acts_first_when_dealer_is_1():
    state = start_hand(config=CONFIG, dealer_seat=1, seed=0)
    # Dealer is seat 1 → SB is seat 1 → acts first preflop
    assert state.acting_player == 1
    # seat 1 = dealer = SB posts 1; seat 0 = BB posts 2
    assert state.street_contributions[1] == CONFIG.small_blind
    assert state.street_contributions[0] == CONFIG.big_blind


def test_current_bet_is_bb():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    assert state.current_bet == CONFIG.big_blind


def test_sb_seat_and_bb_seat():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    assert state.sb_seat == 0
    assert state.bb_seat == 1


def test_total_pot_after_blinds():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    assert state.total_pot == 3  # SB + BB


def test_hole_cards_dealt():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    assert len(state.hole_cards[0]) == 2
    assert len(state.hole_cards[1]) == 2
    # Cards must be distinct
    all_cards = state.hole_cards[0] + state.hole_cards[1]
    assert len(set(all_cards)) == 4


def test_board_empty_preflop():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    assert state.board == []
