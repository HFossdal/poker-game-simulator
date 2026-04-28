"""
CLI rendering: print game state, actions, and hand summaries to the terminal.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from holdem.utils.formatting import (
    card_str, cards_str, hidden_cards, chips, separator, header, BOLD, RESET, CYAN, GREEN, RED, DIM,
)
from holdem.engine.actions import Action, ActionType
from holdem.engine.hand_eval import best_hand, hand_category

if TYPE_CHECKING:
    from holdem.engine.state import GameState
    from holdem.engine.observation import PlayerObservation


def render_state(state: "GameState", human_seat: int) -> None:
    """Print a full game state view for the human player."""
    opp_seat = 1 - human_seat
    print()
    print(header(f"Hand #{state.hand_id}  |  {state.street.label()}", width=54))
    print()

    # Board
    if state.board:
        board_s = cards_str(state.board)
        print(f"  Board: {board_s}")
    else:
        print("  Board: (waiting for flop)")
    print()

    # Stacks and pot
    you_stack = state.stacks[human_seat]
    opp_stack = state.stacks[opp_seat]
    dealer_marker = " (BTN/SB)" if human_seat == state.dealer_seat else " (BB)"
    opp_dealer = " (BTN/SB)" if opp_seat == state.dealer_seat else " (BB)"
    print(f"  You{dealer_marker:10}  stack: {BOLD}{chips(you_stack):>5}{RESET}")
    print(f"  Opponent{opp_dealer:7}  stack: {chips(opp_stack):>5}")
    print(f"  Pot: {BOLD}{chips(state.total_pot)}{RESET}")
    print()

    # Hole cards
    your_cards = cards_str(state.hole_cards[human_seat])
    print(f"  Your hole cards: {BOLD}{your_cards}{RESET}")
    print()


def render_observation(obs: "PlayerObservation") -> None:
    """Print the observation view (used at decision time)."""
    print()
    print(separator(54))
    print(f"  Street: {CYAN}{obs.street.label()}{RESET}   "
          f"Pot: {BOLD}{chips(obs.pot)}{RESET}   "
          f"Your stack: {chips(obs.stack)}")

    if obs.board:
        print(f"  Board:  {cards_str(obs.board)}")
    print(f"  Your cards: {BOLD}{cards_str(obs.hole_cards)}{RESET}")
    print()

    if obs.to_call > 0:
        print(f"  To call: {RED}{chips(obs.to_call)}{RESET}")
    else:
        print(f"  No bet to call.")
    print()


def render_legal_actions(obs: "PlayerObservation") -> None:
    """Print the numbered list of legal actions with bet sizes."""
    print("  Legal actions:")
    for i, action in enumerate(obs.legal_actions, start=1):
        label = _action_label(action, obs)
        print(f"    {DIM}{i}.{RESET} {label}")
    print()


def _action_label(action: Action, obs: "PlayerObservation") -> str:
    t = action.action_type
    if t == ActionType.FOLD:
        return "fold"
    if t == ActionType.CHECK:
        return "check"
    if t == ActionType.CALL:
        return f"call  ({chips(obs.to_call)} chips)"
    if t == ActionType.BET:
        added = action.amount - obs.street_contribution
        pct = int(100 * added / obs.pot) if obs.pot > 0 else 0
        return f"bet   {chips(added)}  ({pct}% of pot)"
    if t == ActionType.RAISE:
        return f"raise to  {chips(action.amount)}"
    if t == ActionType.ALL_IN:
        return f"all-in  ({chips(obs.stack)} chips)"
    return str(action)


def format_action(action: Action, obs: "PlayerObservation") -> str:
    """Return a human-readable action string.

    For BET, shows chips added (not total street contribution) so
    'bet(2)' means the opponent put in 2 more chips, not that their
    total commitment is 2.  RAISE already uses 'raise to X' convention.
    """
    if action.action_type == ActionType.BET:
        added = action.amount - obs.street_contribution
        return f"bet({added})"
    return str(action)


def render_street_change(state: "GameState") -> None:
    """Print a brief banner when the street advances mid-opponent-turn."""
    from holdem.utils.formatting import cards_str
    street_label = state.street.label()
    if state.board:
        board_s = cards_str(state.board)
        print(f"\n  {DIM}-- {street_label}: {board_s} --{RESET}")
    else:
        print(f"\n  {DIM}-- {street_label} --{RESET}")


def render_action_taken(seat: int, action: Action, label: str = "") -> None:
    """Print what a player just did."""
    who = f"Seat {seat}" if not label else label
    print(f"  {DIM}->{RESET} {who}: {GREEN}{action}{RESET}")


def render_hand_result(
    state: "GameState",
    human_seat: int,
    agent_name: str,
    starting_stack: int = 0,
) -> None:
    """Print the hand result including showdown if applicable."""
    print()
    print(separator(54, "-"))

    opp_seat = 1 - human_seat
    profit = state.stacks[human_seat] - starting_stack if starting_stack else None
    if state.winner == human_seat:
        profit_str = f"  (+{profit} chips)" if profit is not None else ""
        print(f"  {GREEN}You win!{RESET}{profit_str}")
    elif state.winner == opp_seat:
        loss_str = f"  ({profit:+d} chips)" if profit is not None else ""
        print(f"  {RED}You lose.{RESET}  Agent {agent_name} wins.{loss_str}")
    else:
        print(f"  Split pot.")

    # Show hands if we reached showdown (board has 5 cards)
    if len(state.board) >= 5:
        board_s = cards_str(state.board)
        print(f"  Board: {board_s}")
        for seat in [0, 1]:
            all_cards = state.hole_cards[seat] + state.board
            score, _ = best_hand(all_cards)
            cat = hand_category(score)
            hole_s = cards_str(state.hole_cards[seat])
            who = "You   " if seat == human_seat else "Agent "
            print(f"  {who}: {hole_s}  -> {cat}")

    print(separator(54, "-"))
    print()
