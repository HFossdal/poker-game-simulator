"""
Hand history recording.

A HandHistory captures all events in a single hand for logging,
replay, and analysis. It serialises to a plain dict for JSON export.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional, TYPE_CHECKING

from holdem.types import Street
from holdem.engine.cards import Card
from holdem.engine.actions import Action

if TYPE_CHECKING:
    from holdem.engine.state import GameState


@dataclass
class ActionEvent:
    """A single action taken during a hand."""
    street: Street
    seat: int
    action: Action
    stack_before: int
    pot_before: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "street": self.street.label(),
            "seat": self.seat,
            "action": str(self.action),
            "stack_before": self.stack_before,
            "pot_before": self.pot_before,
        }


@dataclass
class HandHistory:
    """Full record of one hand."""
    hand_id: int
    seed: Optional[int]
    dealer_seat: int
    hole_cards: list[list[str]]      # [[seat0 card strs], [seat1 card strs]]
    board: list[str]                 # final board card strs
    starting_stacks: list[int]
    final_stacks: list[int]
    winner: Optional[int]            # seat, or None for split
    pot_won: int
    events: list[ActionEvent] = field(default_factory=list)
    agent_names: list[str] = field(default_factory=lambda: ["seat0", "seat1"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "hand_id": self.hand_id,
            "seed": self.seed,
            "dealer_seat": self.dealer_seat,
            "hole_cards": self.hole_cards,
            "board": self.board,
            "starting_stacks": self.starting_stacks,
            "final_stacks": self.final_stacks,
            "winner": self.winner,
            "pot_won": self.pot_won,
            "agent_names": self.agent_names,
            "events": [e.to_dict() for e in self.events],
        }


def build_history(
    state: "GameState",
    starting_stacks: list[int],
    events: list[ActionEvent],
    agent_names: Optional[list[str]] = None,
) -> HandHistory:
    """Construct a HandHistory from a terminal GameState."""
    pot_won = state.total_pot if not state.is_terminal else 0
    if state.is_terminal:
        # Pot has been distributed; derive from stack change
        if state.winner is not None:
            pot_won = state.stacks[state.winner] - (
                starting_stacks[state.winner] - sum(
                    state.street_contributions  # should be 0 at terminal
                )
            )
        else:
            pot_won = 0  # split

    return HandHistory(
        hand_id=state.hand_id,
        seed=state.seed,
        dealer_seat=state.dealer_seat,
        hole_cards=[[str(c) for c in state.hole_cards[s]] for s in [0, 1]],
        board=[str(c) for c in state.board],
        starting_stacks=list(starting_stacks),
        final_stacks=list(state.stacks),
        winner=state.winner,
        pot_won=pot_won,
        events=events,
        agent_names=agent_names or ["seat0", "seat1"],
    )
