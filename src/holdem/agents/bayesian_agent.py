"""
BayesianRangeAgent: equity-based decisions with a Bayesian posterior
over the opponent's hole-card range.

Core idea
---------
A uniform prior is placed over all valid opponent hole-card combos (those
not overlapping with our own cards or the board).  After each observed
opponent action the prior is updated via Bayes' rule:

    P(combo | actions) ? ? P(a? | hand_strength(combo)) x P(combo)

Likelihood model (smooth, differentiable in hand strength s ? [0,1]):
  aggressive (bet/raise/all_in):  L(s) = 0.1 + 0.9 ? s?
  passive    (check/call):        L(s) = 0.1 + 0.9 ? (1?s)?
  fold:                           L(s) = 0.1 + 0.9 ? (1?s)

where k = aggression_factor (default 2.0).  The floor of 0.1 prevents any
combo from being zeroed out by a single action; the posterior always remains
a proper distribution over the full live range.

Strength proxy: the preflop heuristic score is used for all streets.
This is an approximation (preflop strength correlates with but does not
equal postflop equity), chosen for speed.  A richer model would recompute
strength from the current board, at higher computational cost.

Equity estimation
-----------------
n_equity_samples combos are drawn proportional to their posterior weight.
For each, the board is completed randomly (cards not in the known set), and
the resulting hand is compared against ours.  The result is an equity
estimate that accounts for the narrowed range -- unlike a Monte Carlo agent
which samples opponent hands uniformly.

Decision thresholds are identical to MonteCarloEquityAgent so results are
directly comparable.
"""
from __future__ import annotations
import random
from typing import Optional

from holdem.agents.base import Agent
from holdem.agents.action_abstraction import pick_abstract
from holdem.engine.actions import AbstractAction, Action
from holdem.engine.cards import Card, Rank, Suit
from holdem.engine.hand_eval import compare_hands, best_hand
from holdem.engine.observation import PlayerObservation

# All 52 cards -- built once at import time for reuse.
_ALL_CARDS: list[Card] = [Card(r, s) for r in Rank for s in Suit]

# Postflop: map hand category integer (0=High Card ? 8=Straight Flush) to [0,1].
# Used instead of the preflop heuristic once a board is known.
_CATEGORY_STRENGTH: dict[int, float] = {
    0: 0.05,   # High Card
    1: 0.20,   # One Pair
    2: 0.38,   # Two Pair
    3: 0.55,   # Three of a Kind
    4: 0.65,   # Straight
    5: 0.75,   # Flush
    6: 0.85,   # Full House
    7: 0.95,   # Four of a Kind
    8: 1.00,   # Straight Flush / Royal Flush
}

_AGGRESSIVE = frozenset(["bet", "raise", "all_in"])
_PASSIVE = frozenset(["check", "call"])


def _action_class(action_str: str) -> str:
    token = action_str.split("(")[0].strip()
    if token in _AGGRESSIVE:
        return "aggressive"
    if token in _PASSIVE:
        return "passive"
    if token == "fold":
        return "fold"
    return "other"


def _hand_strength(combo: tuple[Card, Card]) -> float:
    """Preflop heuristic strength in [0, 1].  Used as the Bayesian signal."""
    r1, r2 = sorted([c.rank.value for c in combo], reverse=True)
    if r1 == r2:
        return 0.5 + (r1 - 2) / 24.0
    suited = combo[0].suit == combo[1].suit
    base = (r1 * 2.0 + r2) / 45.0
    return min(1.0, max(0.0, base + (0.03 if suited else 0.0) - (r1 - r2) * 0.004))


class BayesianRangeAgent(Agent):
    """
    Equity-based agent with Bayesian opponent range modelling.

    Usage::

        agent = BayesianRangeAgent()          # default settings
        agent = BayesianRangeAgent(n_equity_samples=200, aggression_factor=3.0)

    Parameters
    ----------
    n_equity_samples:
        Combos drawn from the posterior per equity estimate.
        Higher -> more accurate, slower.  50 is a good default.
    aggression_factor:
        Exponent k in the likelihood model.  Higher values produce a
        tighter range inference (bets signal stronger hands more sharply).
    """

    def __init__(
        self,
        name: str = "Bayesian",
        n_equity_samples: int = 50,
        aggression_factor: float = 2.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(name)
        self.n_equity_samples = n_equity_samples
        self.aggression_factor = aggression_factor
        self._rng = random.Random(seed)
        self._weights: dict[tuple[Card, Card], float] = {}
        self._strength_cache: dict[tuple[Card, Card], float] = {}
        self._board_len: int = 0
        self._processed: int = 0
        self._hand_id: Optional[int] = None

    def reset(self) -> None:
        self._weights = {}
        self._strength_cache = {}
        self._board_len = 0
        self._processed = 0
        self._hand_id = None

    def act(self, obs: PlayerObservation) -> Action:
        if obs.hand_id != self._hand_id:
            self._hand_id = obs.hand_id
            self._processed = 0
            self._board_len = 0
            self._init_weights(obs.hole_cards, obs.board)

        self._sync(obs)
        equity = self._weighted_equity(obs.hole_cards, obs.board)
        return self._decide(obs, equity)

    # -- weight management -------------------------------------------------

    def _init_weights(self, hole_cards: list[Card], board: list[Card]) -> None:
        """Uniform prior over all valid opponent combos at hand start."""
        known = set(hole_cards) | set(board)
        pool = [c for c in _ALL_CARDS if c not in known]
        self._weights = {}
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                self._weights[(pool[i], pool[j])] = 1.0

    def _sync(self, obs: PlayerObservation) -> None:
        """Prune newly-dead combos then apply any unseen opponent actions."""
        # Remove combos that conflict with newly dealt board cards.
        if len(obs.board) > self._board_len:
            board_set = set(obs.board)
            dead = [c for c in self._weights if c[0] in board_set or c[1] in board_set]
            for c in dead:
                del self._weights[c]
            self._renormalize()
            self._rebuild_strength_cache(obs.board)
            self._board_len = len(obs.board)

        # Process new opponent actions.
        history = obs.action_history
        for i in range(self._processed, len(history)):
            seat, action_str = history[i]
            if seat != obs.seat:
                self._bayesian_update(action_str)
        self._processed = len(history)

    def _rebuild_strength_cache(self, board: list[Card]) -> None:
        """Recompute postflop hand strength for every live combo given the board.

        Uses the current hand category (best 5 from combo + board) rather than
        the preflop heuristic, giving the Bayesian update a board-aware signal.
        Called once per street transition, not per action.
        """
        self._strength_cache = {}
        for combo in self._weights:
            score, _ = best_hand(list(combo) + board)
            cat = score[0]
            self._strength_cache[combo] = _CATEGORY_STRENGTH.get(cat, 0.5)

    def _bayesian_update(self, action_str: str) -> None:
        """Multiply each combo's weight by its action likelihood, then renormalise."""
        cls = _action_class(action_str)
        if cls == "other":
            return

        k = self.aggression_factor
        for combo in self._weights:
            s = self._strength_cache.get(combo) if self._strength_cache else _hand_strength(combo)
            if cls == "aggressive":
                likelihood = 0.1 + 0.9 * (s ** k)
            elif cls == "passive":
                likelihood = 0.1 + 0.9 * ((1.0 - s) ** k)
            else:  # fold
                likelihood = 0.1 + 0.9 * (1.0 - s)
            self._weights[combo] *= likelihood

        self._renormalize()

    def _renormalize(self) -> None:
        total = sum(self._weights.values())
        if total > 0:
            inv = 1.0 / total
            for k in self._weights:
                self._weights[k] *= inv

    # -- equity estimation -------------------------------------------------

    def _weighted_equity(
        self,
        hole_cards: list[Card],
        board: list[Card],
    ) -> float:
        """
        Draw combos from the posterior, complete the board, compare hands.

        Returns equity in [0, 1].  Accounts for the narrowed range: if the
        opponent has been betting aggressively, strong combos receive higher
        weight and equity is adjusted downward accordingly.
        """
        if not self._weights:
            return 0.5

        combos = list(self._weights.keys())
        weights = list(self._weights.values())
        n = min(self.n_equity_samples, len(combos))
        indices = self._rng.choices(range(len(combos)), weights=weights, k=n)

        known_base = set(hole_cards) | set(board)
        board_needed = 5 - len(board)

        wins = ties = evaluated = 0

        for idx in indices:
            opp = combos[idx]
            if opp[0] in known_base or opp[1] in known_base:
                continue

            if board_needed > 0:
                pool = [c for c in _ALL_CARDS if c not in known_base and c not in opp]
                self._rng.shuffle(pool)
                full_board = board + pool[:board_needed]
            else:
                full_board = board

            result = compare_hands(hole_cards + full_board, list(opp) + full_board)
            if result == 1:
                wins += 1
            elif result == 0:
                ties += 1
            evaluated += 1

        return (wins + 0.5 * ties) / evaluated if evaluated > 0 else 0.5

    # -- decision logic ----------------------------------------------------

    def _fold_equity(self) -> float:
        """Estimated probability opponent folds: 1 ? weighted avg hand strength.

        When the posterior is dominated by weak combos (opponent has been
        passive / checked down), this is high and bluffing becomes profitable.
        """
        if not self._weights:
            return 0.5
        return 1.0 - sum(w * _hand_strength(c) for c, w in self._weights.items())

    def _decide(self, obs: PlayerObservation, equity: float) -> Action:
        pot_odds = obs.to_call / (obs.pot + obs.to_call) if obs.to_call > 0 else 0.0

        if equity >= 0.65:
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.BET_75)
            return pick_abstract(obs, AbstractAction.RAISE_2_5X)

        if equity >= 0.55:
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.BET_33)
            return pick_abstract(obs, AbstractAction.CALL)

        if equity >= 0.45:
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.CHECK)
            if equity > pot_odds:
                return pick_abstract(obs, AbstractAction.CALL)
            return pick_abstract(obs, AbstractAction.FOLD)

        # Low equity -- bluff if fold equity is high enough to be profitable.
        # Bluff frequency 25% when fold equity > 0.55 keeps us unexploitable
        # in the worst case while still pressuring passive opponents.
        if obs.to_call == 0 and self._fold_equity() > 0.55:
            if self._rng.random() < 0.25:
                return pick_abstract(obs, AbstractAction.BET_33)
            return pick_abstract(obs, AbstractAction.CHECK)

        if obs.to_call == 0:
            return pick_abstract(obs, AbstractAction.CHECK)
        if equity > pot_odds:
            return pick_abstract(obs, AbstractAction.CALL)
        return pick_abstract(obs, AbstractAction.FOLD)
