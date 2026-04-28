"""
LooseAggressiveAgent: plays many hands; bets and raises frequently.

Behaviour:
  - Enters most pots (VPIP ~80%)
  - Bets or raises when given the chance (~70% aggression frequency)
  - Uses large sizing (125% pot bets, 4x raises)
  - Bluffs freely on all streets
  - Only folds to large bets with very weak hands

This agent will tend to lose chips to tighter agents over the long run,
but applies significant pressure and can exploit over-folders.
"""
from __future__ import annotations
import random
from typing import Optional

from holdem.agents.base import Agent
from holdem.agents.action_abstraction import pick_abstract
from holdem.engine.actions import AbstractAction, Action
from holdem.engine.observation import PlayerObservation
from holdem.types import Street


class LooseAggressiveAgent(Agent):
    """Aggressive, wide-range agent that bets and raises frequently."""

    def __init__(self, name: str = "LAG", seed: Optional[int] = None) -> None:
        super().__init__(name)
        self._rng = random.Random(seed)

    def act(self, obs: PlayerObservation) -> Action:
        r = self._rng.random()

        if obs.to_call == 0:
            # No bet to call: check or bet aggressively
            if r < 0.70:
                return pick_abstract(obs, AbstractAction.BET_125)
            return pick_abstract(obs, AbstractAction.CHECK)
        else:
            # Facing a bet: raise, call, or occasionally fold
            pot_odds = obs.to_call / (obs.pot + obs.to_call)
            if r < 0.40:
                return pick_abstract(obs, AbstractAction.RAISE_4X)
            if r < 0.85 or pot_odds < 0.35:
                return pick_abstract(obs, AbstractAction.CALL)
            return pick_abstract(obs, AbstractAction.FOLD)
