"""
KellyCriterionAgent: sizes bets proportionally to estimated edge.

The Kelly criterion finds the bet fraction that maximises the long-run
geometric growth rate of a bankroll: f* = edge / variance.

For poker decisions:

  Calling:  f* = equity - (1 - equity) * (to_call / pot)
            Positive f* means the call has positive expected growth;
            magnitude reflects how comfortable the call is.

  Betting:  f* = 2 * equity - 1   (symmetric Kelly at even-money base)
            f* <= 0 -> check (no edge to press)
            f* > 0  -> bet size scales with edge

These are simplified forms. The calling formula is exact for a binary
win/lose outcome with pot odds b = pot/to_call. The betting formula
assumes roughly even-money payoff and is used only to select bet size,
not to compute exact EV.

Limitations:
  - Equity is estimated via Monte Carlo (noisy at 200 rollouts).
  - Opponent modelling assumes a uniformly random holding.
  - True Kelly requires accurate edge estimates; rollout noise causes
    sizing to deviate from the theoretical optimum.
"""
from __future__ import annotations
import random
from typing import Optional

from holdem.agents.base import Agent
from holdem.agents.action_abstraction import pick_abstract
from holdem.agents.monte_carlo_equity import estimate_equity
from holdem.engine.actions import AbstractAction, Action
from holdem.engine.observation import PlayerObservation

DEFAULT_ROLLOUTS = 200


class KellyCriterionAgent(Agent):
    """
    Kelly criterion agent: edge-proportional bet sizing via MC equity.

    Bet size thresholds on Kelly fraction f*:
        f* <= 0          -> check / fold
        0  < f* < 0.10   -> BET_33  (thin edge, small bet)
        0.10 <= f* < 0.25 -> BET_75
        0.25 <= f* < 0.40 -> BET_125
        f* >= 0.40       -> ALL_IN  (large edge, maximum pressure)
    """

    def __init__(
        self,
        name: str = "Kelly",
        n_rollouts: int = DEFAULT_ROLLOUTS,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(name)
        self.n_rollouts = n_rollouts
        self._rng = random.Random(seed)

    def act(self, obs: PlayerObservation) -> Action:
        equity = estimate_equity(
            hole_cards=obs.hole_cards,
            board=obs.board,
            n_rollouts=self.n_rollouts,
            rng=self._rng,
        )
        return self._decide(obs, equity)

    def _decide(self, obs: PlayerObservation, equity: float) -> Action:
        if obs.to_call > 0:
            return self._call_decision(obs, equity)
        return self._bet_decision(obs, equity)

    def _call_decision(self, obs: PlayerObservation, equity: float) -> Action:
        # f* = equity - (1 - equity) * (to_call / pot)
        # Equivalent to: f* > 0  ?  equity > pot_odds
        pot = obs.pot
        if pot <= 0:
            return pick_abstract(obs, AbstractAction.FOLD)
        kelly_f = equity - (1.0 - equity) * (obs.to_call / pot)
        if kelly_f > 0:
            return pick_abstract(obs, AbstractAction.CALL)
        return pick_abstract(obs, AbstractAction.FOLD)

    def _bet_decision(self, obs: PlayerObservation, equity: float) -> Action:
        # Symmetric Kelly: f* = 2 * equity - 1
        kelly_f = 2.0 * equity - 1.0
        if kelly_f <= 0:
            return pick_abstract(obs, AbstractAction.CHECK)
        if kelly_f < 0.10:
            return pick_abstract(obs, AbstractAction.BET_33)
        if kelly_f < 0.25:
            return pick_abstract(obs, AbstractAction.BET_75)
        if kelly_f < 0.40:
            return pick_abstract(obs, AbstractAction.BET_125)
        return pick_abstract(obs, AbstractAction.ALL_IN)
