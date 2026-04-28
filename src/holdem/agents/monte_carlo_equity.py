"""
MonteCarloEquityAgent: uses Monte Carlo rollouts to estimate equity.

Decision process:
  1. Estimate equity via random opponent-hand / board rollouts.
  2. Compare equity to pot odds to determine EV of calling.
  3. Use equity thresholds to decide bet size and aggression.

This is the most sophisticated baseline agent. It is still quite
beatable by range-aware agents but demonstrates the core idea of
probability-aware decision making.

Equity estimation:
  - Simulates `n_rollouts` random completions of the hand.
  - For each rollout: deal random opponent hole cards (from cards
    not known to us), complete the board, evaluate both hands.
  - Returns fraction of rollouts where our hand wins or ties.

Limitations:
  - Assumes opponent has a uniformly random holding.
  - No range narrowing based on action history.
  - These limitations are documented honestly; this is a baseline,
    not a solver.
"""
from __future__ import annotations
import random
from typing import Optional

from holdem.agents.base import Agent
from holdem.agents.action_abstraction import pick_abstract
from holdem.engine.actions import AbstractAction, Action
from holdem.engine.cards import Card
from holdem.engine.deck import Deck
from holdem.engine.hand_eval import compare_hands
from holdem.engine.observation import PlayerObservation
from holdem.types import Street


# Default rollout count per decision: 200 is fast enough for interactive
# play and gives reasonable estimates. Increase for higher fidelity.
DEFAULT_ROLLOUTS = 200


class MonteCarloEquityAgent(Agent):
    """
    Equity-based agent using Monte Carlo simulation.

    Decision thresholds (heads-up equity):
      > 0.65: bet/raise (strong favourite)
      0.45-0.65: call or small bet (slight edge or close)
      < 0.45 but > pot_odds: marginal call
      < pot_odds: fold
    """

    def __init__(
        self,
        name: str = "MonteCarlo",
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
        pot_odds = (
            obs.to_call / (obs.pot + obs.to_call) if obs.to_call > 0 else 0.0
        )

        if equity >= 0.65:
            # Strong hand: value bet or raise
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.BET_75)
            return pick_abstract(obs, AbstractAction.RAISE_2_5X)

        if equity >= 0.55:
            # Moderate advantage: bet small or call
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.BET_33)
            return pick_abstract(obs, AbstractAction.CALL)

        if equity >= 0.45:
            # Slight edge: check or call if price is right
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.CHECK)
            if equity > pot_odds:
                return pick_abstract(obs, AbstractAction.CALL)
            return pick_abstract(obs, AbstractAction.FOLD)

        # Negative equity vs pot odds
        if obs.to_call == 0:
            return pick_abstract(obs, AbstractAction.CHECK)
        if equity > pot_odds:
            return pick_abstract(obs, AbstractAction.CALL)
        return pick_abstract(obs, AbstractAction.FOLD)


# -- equity estimation -----------------------------------------------------


def estimate_equity(
    hole_cards: list[Card],
    board: list[Card],
    n_rollouts: int = DEFAULT_ROLLOUTS,
    rng: Optional[random.Random] = None,
    known_dead: Optional[list[Card]] = None,
) -> float:
    """Monte Carlo equity estimate for hole_cards against a random opponent.

    Args:
        hole_cards:   Our 2 hole cards.
        board:        Community cards dealt so far (0-5 cards).
        n_rollouts:   Number of random completions to simulate.
        rng:          Random generator instance for reproducibility.
        known_dead:   Extra cards known to be out of play (e.g., mucked hands).

    Returns:
        Equity in [0, 1] -- fraction of rollouts won or tied.
    """
    if rng is None:
        rng = random.Random()

    # Cards not available for sampling
    used: set = set(hole_cards) | set(board)
    if known_dead:
        used |= set(known_dead)

    # Build sampling pool: all 52 cards minus known cards
    pool: list[Card] = _build_pool(used)

    wins = 0
    ties = 0

    board_needed = 5 - len(board)

    for _ in range(n_rollouts):
        rng.shuffle(pool)
        # Deal opponent 2 cards from pool
        opp_hole = pool[:2]
        remaining = pool[2:]

        # Complete the board
        extra_board = remaining[:board_needed]
        full_board = board + extra_board

        our_cards = hole_cards + full_board
        opp_cards = opp_hole + full_board

        result = compare_hands(our_cards, opp_cards)
        if result == 1:
            wins += 1
        elif result == 0:
            ties += 1

    return (wins + 0.5 * ties) / n_rollouts


def _build_pool(used: set) -> list[Card]:
    """All 52 cards not in `used`."""
    from holdem.engine.cards import Rank, Suit
    return [
        Card(rank=r, suit=s)
        for s in Suit
        for r in Rank
        if Card(rank=r, suit=s) not in used
    ]
