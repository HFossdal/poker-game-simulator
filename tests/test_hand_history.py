"""
Tests for hand history recording.
"""
import pytest
from holdem.config import GameConfig
from holdem.engine.transition import start_hand, apply_action
from holdem.engine.actions import fold, call, check, all_in, ActionType
from holdem.engine.history import ActionEvent, build_history
from holdem.types import Street


CONFIG = GameConfig(small_blind=1, big_blind=2, starting_stack=100)


def test_history_records_actions():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, call())
    apply_action(state, check())
    # action_history has 2 entries
    assert len(state.action_history) == 2


def test_history_fold_recorded():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, fold())
    assert len(state.action_history) == 1
    seat, action = state.action_history[0]
    assert seat == 0  # SB folded
    assert action.action_type == ActionType.FOLD


def test_build_history_structure():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    starting_stacks = list(state.stacks)
    events: list[ActionEvent] = []

    while not state.is_terminal:
        from holdem.engine.rules import legal_actions
        actor = state.acting_player
        action = legal_actions(state)[0]  # pick first legal action
        events.append(ActionEvent(
            street=state.street,
            seat=actor,
            action=action,
            stack_before=state.stacks[actor],
            pot_before=state.total_pot,
        ))
        apply_action(state, action)

    hist = build_history(state, starting_stacks, events, ["AgentA", "AgentB"])
    d = hist.to_dict()

    assert d["hand_id"] == 0
    assert d["dealer_seat"] == 0
    assert len(d["hole_cards"]) == 2
    assert len(d["hole_cards"][0]) == 2
    assert len(d["events"]) == len(events)


def test_event_dict_has_required_keys():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    apply_action(state, fold())
    seat, action = state.action_history[0]
    event = ActionEvent(
        street=Street.PREFLOP,
        seat=seat,
        action=action,
        stack_before=100,
        pot_before=3,
    )
    d = event.to_dict()
    for key in ("street", "seat", "action", "stack_before", "pot_before"):
        assert key in d


def test_history_final_stacks_correct():
    state = start_hand(config=CONFIG, dealer_seat=0, seed=0)
    starting_stacks = list(state.stacks)
    apply_action(state, fold())
    hist = build_history(state, starting_stacks, [])
    # Seat 1 wins the pot, seat 0 folded
    assert sum(hist.final_stacks) == sum(starting_stacks) + CONFIG.small_blind + CONFIG.big_blind
