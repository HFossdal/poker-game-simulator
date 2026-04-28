"""
PlayerObservation: the information an agent receives each decision.

This deliberately omits the Deck and the opponent's hole cards.
An agent may only see its own hole cards, the community board,
and the public game state.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from holdem.types import Street
from holdem.engine.cards import Card
from holdem.engine.actions import Action, AbstractAction

if TYPE_CHECKING:
    from holdem.engine.state import GameState


@dataclass
class PlayerObservation:
    """Everything a player (human or agent) can see at decision time."""

    # Identity
    seat: int           # this player's seat (0 or 1)
    hand_id: int

    # Cards
    hole_cards: list[Card]   # this player's private cards
    board: list[Card]        # community cards so far

    # Money
    stack: int               # this player's chips
    opponent_stack: int
    pot: int                 # total pot including all street contributions
    to_call: int             # amount needed to call (0 if no bet)
    street_contribution: int # what this player has already put in this street

    # Street state
    street: Street
    acting_player: int       # always == seat (it's their turn)

    # Action history: (seat, str(action)) pairs
    action_history: list[tuple[int, str]]

    # Legal options
    legal_actions: list[Action]
    legal_abstract_actions: list[AbstractAction]

    # Dealer seat (useful for positional reasoning)
    dealer_seat: int


def make_observation(state: "GameState", seat: int) -> PlayerObservation:
    """Build a PlayerObservation for the given seat from a GameState."""
    from holdem.engine.rules import legal_actions, legal_abstract_actions

    opponent = 1 - seat
    return PlayerObservation(
        seat=seat,
        hand_id=state.hand_id,
        hole_cards=list(state.hole_cards[seat]),
        board=list(state.board),
        stack=state.stacks[seat],
        opponent_stack=state.stacks[opponent],
        pot=state.total_pot,
        to_call=state.to_call,
        street_contribution=state.street_contributions[seat],
        street=state.street,
        acting_player=seat,
        action_history=[(s, str(a)) for s, a in state.action_history],
        legal_actions=legal_actions(state),
        legal_abstract_actions=legal_abstract_actions(state),
        dealer_seat=state.dealer_seat,
    )
