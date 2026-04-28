"""
GameState: the complete mutable state of a heads-up Hold'em hand.

Design notes:
  - The Deck is part of state so board cards can be dealt incrementally.
  - Agents never receive the GameState directly; they receive a
    PlayerObservation (see observation.py) which omits the deck and
    the opponent's hole cards.
  - street_contributions tracks what each player has put in on the
    CURRENT street only. Previous streets are summarised in `pot`.

Heads-up positional rules (documented explicitly):
  - dealer_seat is the button. In heads-up, dealer == small blind.
  - Preflop action order: SB (dealer) acts FIRST.
  - Postflop action order: SB (dealer) acts LAST (non-dealer acts first).
  - This is the reverse of full-ring conventions and is intentional.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from holdem.config import GameConfig
from holdem.types import Street
from holdem.engine.cards import Card
from holdem.engine.deck import Deck
from holdem.engine.actions import Action


@dataclass
class GameState:
    # -- identity -------------------------------------------------------
    hand_id: int
    seed: Optional[int]
    config: GameConfig

    # -- positions ------------------------------------------------------
    dealer_seat: int  # 0 or 1. This player is button AND small blind preflop.

    # -- cards ----------------------------------------------------------
    hole_cards: list[list[Card]]  # hole_cards[seat][0..1]
    board: list[Card]             # community cards, 0-5
    deck: Deck                    # remaining deck (not shown to agents)

    # -- money ----------------------------------------------------------
    stacks: list[int]              # current chip counts per seat
    pot: int                       # chips from completed streets
    street_contributions: list[int]  # chips each player has put in this street
    current_bet: int               # max(street_contributions)
    last_raise_size: int           # increment of most recent bet/raise (for min-raise)

    # -- street / action sequencing -------------------------------------
    street: Street
    acting_player: int             # whose turn it is (0 or 1)
    has_acted: list[bool]          # reset to [False, False] on each bet/raise
    all_in: list[bool]             # True if the player has no chips remaining

    # -- terminal -------------------------------------------------------
    is_terminal: bool
    winner: Optional[int]          # 0, 1, or None (split pot)

    # -- hand history ---------------------------------------------------
    action_history: list[tuple[int, Action]] = field(default_factory=list)
    # (seat, action) pairs in order

    # -- derived helpers (read-only properties) -------------------------

    @property
    def total_pot(self) -> int:
        """All chips currently at stake: pot + current street contributions."""
        return self.pot + sum(self.street_contributions)

    @property
    def to_call(self) -> int:
        """How many chips the acting player must add to call."""
        return max(0, self.current_bet - self.street_contributions[self.acting_player])

    @property
    def non_dealer_seat(self) -> int:
        return 1 - self.dealer_seat

    @property
    def bb_seat(self) -> int:
        """Big blind seat (non-dealer in heads-up)."""
        return self.non_dealer_seat

    @property
    def sb_seat(self) -> int:
        """Small blind seat (dealer in heads-up)."""
        return self.dealer_seat
