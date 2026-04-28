"""
Showdown settlement: evaluate hands and award the pot.

Called after all board cards are dealt and betting is complete.
In heads-up there are no side pots; excess from an all-in call
is returned to the player who put in more (handled in transition.py
before this is called).
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from holdem.engine.hand_eval import best_hand, hand_category, compare_hands

if TYPE_CHECKING:
    from holdem.engine.state import GameState


def resolve_showdown(state: "GameState") -> None:
    """Determine winner(s), distribute the pot, and mark state terminal.

    Assumes:
    - state.pot holds all contested chips (street_contributions have
      already been moved to pot or returned as excess by _close_street).
    - The board has been completed (5 cards or however many remain if
      a player folded before river -- but that case is handled by fold logic).
    """
    total_pot = state.pot + sum(state.street_contributions)
    # Ensure street contributions are cleared (should be 0 at this point)
    state.pot = total_pot
    state.street_contributions = [0, 0]

    seat0_cards = state.hole_cards[0] + state.board
    seat1_cards = state.hole_cards[1] + state.board

    result = compare_hands(seat0_cards, seat1_cards)

    if result == 1:
        state.winner = 0
        state.stacks[0] += total_pot
    elif result == -1:
        state.winner = 1
        state.stacks[1] += total_pot
    else:
        # Split pot: extra chip (if any) goes to the first-to-act seat (conventional)
        state.winner = None
        half = total_pot // 2
        odd = total_pot % 2
        state.stacks[0] += half + odd
        state.stacks[1] += half

    state.pot = 0
    state.is_terminal = True


def showdown_description(state: "GameState") -> str:
    """Human-readable summary of the showdown result."""
    if not state.is_terminal:
        return "(hand still in progress)"

    if len(state.board) < 5 and state.winner is not None:
        # Fold before showdown -- no cards to describe
        return f"Seat {state.winner} wins (opponent folded)"

    lines = []
    for seat in [0, 1]:
        all_cards = state.hole_cards[seat] + state.board
        score, _ = best_hand(all_cards)
        cat = hand_category(score)
        cards_str = " ".join(str(c) for c in state.hole_cards[seat])
        lines.append(f"  Seat {seat}: {cards_str}  -> {cat}")

    if state.winner is None:
        lines.append("  Result: split pot")
    else:
        lines.append(f"  Result: seat {state.winner} wins")

    board_str = " ".join(str(c) for c in state.board)
    return f"Board: {board_str}\n" + "\n".join(lines)
