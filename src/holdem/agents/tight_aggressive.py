"""
TightAggressiveAgent: plays few hands but bets and raises strongly when in.

Behaviour summary:
  Preflop:
    - Premium hands (TT+, AK, AQ): raise
    - Playable hands (77-99, AJ, KQ, suited connectors): call or small raise
    - Weak hands: check if free, otherwise fold

  Postflop:
    - Strong board equity (>= 0.65): bet 75% pot or raise
    - Medium equity (0.40-0.65): call if pot odds justify it; otherwise check
    - Weak equity (< 0.40): check if free, otherwise fold

Equity is approximated by hand-category heuristics; no Monte Carlo here.
See MonteCarloEquityAgent for rollout-based equity estimation.
"""
from __future__ import annotations
import random
from typing import Optional

from holdem.agents.base import Agent
from holdem.agents.action_abstraction import pick_abstract
from holdem.engine.actions import AbstractAction, Action
from holdem.engine.observation import PlayerObservation
from holdem.types import Street


class TightAggressiveAgent(Agent):
    """Rule-based TAG agent using hand-strength heuristics."""

    def __init__(self, name: str = "TAG", seed: Optional[int] = None) -> None:
        super().__init__(name)
        self._rng = random.Random(seed)

    def act(self, obs: PlayerObservation) -> Action:
        if obs.street == Street.PREFLOP:
            return self._preflop(obs)
        return self._postflop(obs)

    # -- preflop ----------------------------------------------------------

    def _preflop(self, obs: PlayerObservation) -> Action:
        strength = _preflop_strength(obs)

        if strength >= 0.80:
            return pick_abstract(obs, AbstractAction.RAISE_2_5X)
        if strength >= 0.55:
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.CHECK)
            return pick_abstract(obs, AbstractAction.CALL)
        # Weak: check if free, else fold
        if obs.to_call == 0:
            return pick_abstract(obs, AbstractAction.CHECK)
        return pick_abstract(obs, AbstractAction.FOLD)

    # -- postflop ---------------------------------------------------------

    def _postflop(self, obs: PlayerObservation) -> Action:
        equity = _postflop_equity_estimate(obs)
        pot_odds_frac = (
            obs.to_call / (obs.pot + obs.to_call) if obs.to_call > 0 else 0.0
        )

        if equity >= 0.65:
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.BET_75)
            return pick_abstract(obs, AbstractAction.RAISE_2_5X)

        if equity >= 0.40:
            if obs.to_call > 0 and equity > pot_odds_frac:
                return pick_abstract(obs, AbstractAction.CALL)
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.CHECK)
            return pick_abstract(obs, AbstractAction.FOLD)

        # Weak equity
        if obs.to_call == 0:
            return pick_abstract(obs, AbstractAction.CHECK)
        return pick_abstract(obs, AbstractAction.FOLD)


# -- equity helpers --------------------------------------------------------


def _preflop_strength(obs: PlayerObservation) -> float:
    """Rough preflop hand strength [0, 1] for heads-up."""
    c0, c1 = obs.hole_cards
    r0, r1 = sorted([c0.rank.value, c1.rank.value], reverse=True)
    suited = c0.suit == c1.suit
    paired = r0 == r1

    if paired:
        if r0 >= 10: return 0.90
        if r0 >= 7:  return 0.65
        return 0.50

    if r0 == 14:  # Ace high
        if r1 >= 13: return 0.88  # AK
        if r1 >= 12: return 0.80  # AQ
        if r1 >= 11: return 0.72  # AJ
        if r1 >= 10: return 0.65  # AT
        return 0.55 if suited else 0.45

    if r0 == 13 and r1 >= 12:  # KQ
        return 0.72 if suited else 0.65

    gap = r0 - r1
    if r0 >= 10 and gap <= 2:
        return 0.52 if suited else 0.45

    if suited and gap <= 1:
        return 0.45

    return 0.35


def _postflop_equity_estimate(obs: PlayerObservation) -> float:
    """Rough equity estimate from hand category on the current board."""
    from holdem.engine.hand_eval import (
        best_hand,
        STRAIGHT_FLUSH, FOUR_OF_A_KIND, FULL_HOUSE,
        FLUSH, STRAIGHT, THREE_OF_A_KIND, TWO_PAIR, ONE_PAIR,
    )

    all_cards = obs.hole_cards + obs.board
    if len(all_cards) < 5:
        return _preflop_strength(obs)

    score, _ = best_hand(all_cards)
    cat = score[0]

    if cat >= STRAIGHT_FLUSH:  return 0.97
    if cat == FOUR_OF_A_KIND:  return 0.95
    if cat == FULL_HOUSE:      return 0.90
    if cat == FLUSH:           return 0.82
    if cat == STRAIGHT:        return 0.78
    if cat == THREE_OF_A_KIND: return 0.70
    if cat == TWO_PAIR:        return 0.62
    if cat == ONE_PAIR:        return 0.52
    return 0.35  # high card only
