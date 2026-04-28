"""
RuleBasedHeuristicAgent: a more structured rule-based agent.

This agent combines:
  - Preflop hand strength categorisation
  - Postflop hand-category equity estimation
  - Pot-odds calculation for calling decisions
  - Positional awareness (dealer vs non-dealer)
  - Bet sizing proportional to hand strength

It is more sophisticated than the TAG agent but still uses no Monte Carlo.

Design: rules are explicit and commented so behaviour is inspectable.
"""
from __future__ import annotations
import random
from typing import Optional

from holdem.agents.base import Agent
from holdem.agents.action_abstraction import pick_abstract
from holdem.agents.tight_aggressive import _preflop_strength, _postflop_equity_estimate
from holdem.engine.actions import AbstractAction, Action
from holdem.engine.observation import PlayerObservation
from holdem.types import Street


class RuleBasedHeuristicAgent(Agent):
    """
    Multi-factor heuristic agent.

    Decision factors per street:
      Preflop:
        - Hand strength (from lookup table)
        - Position (in position = dealer = last to act postflop)
        - Raise size depends on strength
      Postflop:
        - Equity estimate (from hand category)
        - Pot odds
        - Continuation betting logic
        - Stack-to-pot ratio (very short SPR -> commit; very deep -> cautious)
    """

    def __init__(self, name: str = "RuleBased", seed: Optional[int] = None) -> None:
        super().__init__(name)
        self._rng = random.Random(seed)
        self._raised_preflop: bool = False  # track if we raised preflop (for cbet logic)

    def reset(self) -> None:
        self._raised_preflop = False

    def act(self, obs: PlayerObservation) -> Action:
        if obs.street == Street.PREFLOP:
            return self._act_preflop(obs)
        return self._act_postflop(obs)

    # -- preflop ----------------------------------------------------------

    def _act_preflop(self, obs: PlayerObservation) -> Action:
        strength = _preflop_strength(obs)
        in_position = obs.seat == obs.dealer_seat  # dealer acts last postflop

        self._raised_preflop = False

        if obs.to_call == 0:
            # No bet to call (checked to us or no open yet)
            if strength >= 0.80:
                self._raised_preflop = True
                return pick_abstract(obs, AbstractAction.BET_75)
            if strength >= 0.50 and in_position:
                self._raised_preflop = True
                return pick_abstract(obs, AbstractAction.BET_33)
            return pick_abstract(obs, AbstractAction.CHECK)
        else:
            # Facing a bet
            if strength >= 0.80:
                self._raised_preflop = True
                return pick_abstract(obs, AbstractAction.RAISE_2_5X)
            if strength >= 0.55:
                return pick_abstract(obs, AbstractAction.CALL)
            if strength >= 0.45 and in_position:
                return pick_abstract(obs, AbstractAction.CALL)
            return pick_abstract(obs, AbstractAction.FOLD)

    # -- postflop ---------------------------------------------------------

    def _act_postflop(self, obs: PlayerObservation) -> Action:
        equity = _postflop_equity_estimate(obs)
        pot_odds = obs.to_call / (obs.pot + obs.to_call) if obs.to_call > 0 else 0.0
        in_position = obs.seat == obs.dealer_seat
        spr = obs.stack / obs.pot if obs.pot > 0 else 99.0

        # Continuation bet: we raised preflop and checked to us on flop
        if obs.street == Street.FLOP and self._raised_preflop and obs.to_call == 0:
            if equity >= 0.50 or self._rng.random() < 0.50:  # 50% bluff cbet
                return pick_abstract(obs, AbstractAction.BET_75)
            return pick_abstract(obs, AbstractAction.CHECK)

        # Very short SPR: commit with any decent equity
        if spr < 2.0 and equity >= 0.40:
            if obs.to_call > 0:
                return pick_abstract(obs, AbstractAction.CALL)
            return pick_abstract(obs, AbstractAction.BET_75)

        # Strong: value bet or raise
        if equity >= 0.68:
            if obs.to_call == 0:
                bet_size = AbstractAction.BET_75 if equity < 0.85 else AbstractAction.BET_125
                return pick_abstract(obs, bet_size)
            return pick_abstract(obs, AbstractAction.RAISE_2_5X)

        # Medium: call if price is right; bet small in position
        if equity >= 0.45:
            if obs.to_call > 0 and equity > pot_odds:
                return pick_abstract(obs, AbstractAction.CALL)
            if obs.to_call == 0:
                if in_position and equity >= 0.55:
                    return pick_abstract(obs, AbstractAction.BET_33)
                return pick_abstract(obs, AbstractAction.CHECK)
            return pick_abstract(obs, AbstractAction.FOLD)

        # Weak: give up unless free
        if obs.to_call == 0:
            return pick_abstract(obs, AbstractAction.CHECK)
        return pick_abstract(obs, AbstractAction.FOLD)
