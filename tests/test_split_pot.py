"""
Tests for split pot and all-in handling.
"""
import pytest
from holdem.config import GameConfig
from holdem.engine.cards import Card
from holdem.engine.transition import start_hand, apply_action
from holdem.engine.actions import fold, check, call, all_in, raise_to
from holdem.engine.settlement import resolve_showdown


CONFIG = GameConfig(small_blind=1, big_blind=2, starting_stack=100)


def test_all_in_and_call_reaches_showdown():
    """All-in + call should run out the board and reach showdown."""
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    # SB goes all-in, BB calls
    apply_action(state, all_in())
    apply_action(state, call())
    assert state.is_terminal
    assert len(state.board) == 5


def test_all_in_chips_correct():
    """After all-in and call, total chips must be conserved."""
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    total_before = sum(state.stacks) + state.total_pot
    apply_action(state, all_in())
    apply_action(state, call())
    total_after = sum(state.stacks)
    assert total_before == total_after


def test_fold_chips_conserved():
    """After a fold, total chips are conserved."""
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    total_before = sum(state.stacks) + state.total_pot
    apply_action(state, fold())
    total_after = sum(state.stacks)
    assert total_before == total_after


def test_full_hand_chips_conserved():
    """Chips are conserved through a full checked-down hand."""
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    total_before = sum(state.stacks) + state.total_pot
    apply_action(state, call())
    apply_action(state, check())
    while not state.is_terminal:
        apply_action(state, check())
    total_after = sum(state.stacks)
    assert total_before == total_after


def test_all_in_for_less_chips_conserved():
    """All-in for less than the bet: excess returned and chips conserved."""
    state = start_hand(
        config=GameConfig(1, 2, 100),
        dealer_seat=0,
        stacks=[100, 10],  # BB (seat 1) has only 10 chips
        seed=0,
    )
    total_before = 110  # 100 + 10
    # SB (seat 0) goes all-in (100 chips total)
    apply_action(state, all_in())
    # BB (seat 1): stack=8, to_call=98 → stack < to_call → only ALL_IN available
    from holdem.engine.rules import legal_actions as get_legal
    from holdem.engine.actions import ActionType as AT
    legal_types = {a.action_type for a in get_legal(state)}
    assert AT.ALL_IN in legal_types
    assert AT.CALL not in legal_types
    apply_action(state, all_in())
    total_after = sum(state.stacks)
    assert total_before == total_after


def test_split_pot_when_board_plays():
    """
    When both players have the same 5-card hand (board plays),
    the pot should be split.
    """
    from holdem.engine.cards import Card
    # Construct a state where the board is a royal flush (beats any hole cards).
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    state.board = [
        Card.from_str("As"), Card.from_str("Ks"), Card.from_str("Qs"),
        Card.from_str("Js"), Card.from_str("Ts"),
    ]
    state.hole_cards[0] = [Card.from_str("2c"), Card.from_str("3d")]
    state.hole_cards[1] = [Card.from_str("4c"), Card.from_str("5d")]
    # Zero out stacks so we can cleanly verify the pot distribution.
    pot_size = 20
    state.stacks = [0, 0]
    state.pot = pot_size
    state.street_contributions = [0, 0]
    resolve_showdown(state)
    # Both play the board (royal flush) → split
    assert state.winner is None
    assert sum(state.stacks) == pot_size  # pot fully distributed back
