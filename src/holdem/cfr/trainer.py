"""
Vanilla CFR trainer for abstracted heads-up Hold'em.

Algorithm: vanilla (full-tree) CFR -- every iteration traverses the complete
game tree and updates regrets for both players simultaneously. The average
strategy (strategy_sum) converges to an approximate Nash equilibrium.

Game abstraction
----------------
Actions:
  FOLD (0)         -- fold when facing a bet
  CHECK_CALL (1)   -- check (no bet) or call (facing bet)
  BET_33 (2)       -- open bet 33% of pot
  BET_75 (3)       -- open bet 75% of pot
  RAISE_2_5X (4)   -- raise 2.5x (adds 1.5x current bet on top of call)

The bet sizes match the evaluation engine's action abstraction vocabulary,
so trained strategies transfer cleanly to tournament play.

History encoding: F=fold, C=check/call, B=bet (any size), R=raise.
BET_33 and BET_75 both record 'B' in the history; the strategy table
distinguishes them via action index, but history captures "a bet occurred."

Max raises/street: MAX_RAISES (= 2)
Preflop buckets: 8  (hand-strength heuristic)
Postflop buckets: 5  (equity from 30-sample Monte Carlo)

Stack tracking
--------------
stack0 / stack1 decrease as players commit chips. The pot is derived:
    pot = 2 * starting_stack - stack0 - stack1

Player 0 EV conventions (zero-sum; player 1 EV = -EV_0):
    player 0 wins:  EV =  starting_stack - stack1
    player 1 wins:  EV =  stack0 - starting_stack
    split pot:      EV = (stack0 - stack1) / 2

Heads-up positional rules
--------------------------
Preflop:  player 0 (SB/dealer) acts first.  to_call = sb (matches BB).
Postflop: player 1 (BB/non-dealer) acts first.  to_call = 0.

Street ending rule
------------------
A CHECK_CALL ends the current street iff:
  (a) to_call > 0 AND raise_count > 0  (responding to a bet/raise), OR
  (b) to_call == 0 AND street_hist is non-empty  (second check in a row).

Information set key format
--------------------------
    "{acting_player}|{street}|{hand_bucket}|{full_action_history}"
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Optional

from holdem.cfr.abstraction import preflop_bucket, postflop_bucket
from holdem.cfr.strategy import CFRStrategy, N_ACTIONS
from holdem.engine.cards import Card
from holdem.engine.deck import Deck
from holdem.engine.hand_eval import compare_hands

FOLD       = 0
CHECK_CALL = 1
BET_33     = 2
BET_75     = 3
RAISE_2_5X = 4

_BOARD_CARDS_PER_STREET = [0, 3, 4, 5]

# History characters
_HIST_CHECK_CALL = "C"
_HIST_BET        = "B"
_HIST_RAISE      = "R"
_HIST_FOLD       = "F"


class CFRTrainer:
    """
    Trains an approximate Nash equilibrium strategy via vanilla CFR.

    The action abstraction matches the evaluation engine:
      no-bet  -> CHECK_CALL | BET_33 | BET_75
      facing  -> FOLD | CHECK_CALL | RAISE_2_5X

    Usage::

        trainer = CFRTrainer()
        trainer.train(n_iterations=50_000, seed=42)
        strategy = trainer.get_average_strategy()
        strategy.save("models/cfr_strategy.json")
    """

    MAX_RAISES = 2

    def __init__(
        self,
        starting_stack: float = 100.0,
        big_blind: float = 1.0,
    ) -> None:
        self.starting_stack = starting_stack
        self.bb = big_blind
        self.sb = big_blind / 2.0
        self.regrets:      dict[str, list[float]] = defaultdict(lambda: [0.0] * N_ACTIONS)
        self.strategy_sum: dict[str, list[float]] = defaultdict(lambda: [0.0] * N_ACTIONS)
        self.iterations: int = 0

    # -- public API --------------------------------------------------------

    def train(
        self,
        n_iterations: int,
        seed: Optional[int] = None,
        verbose: bool = True,
        log_interval: int = 10_000,
    ) -> None:
        """Run vanilla CFR for n_iterations."""
        rng = random.Random(seed)
        for i in range(n_iterations):
            self._bucket_cache: dict[tuple[int, int], int] = {}
            hole0, hole1, board = self._deal(rng)
            showdown_winner = compare_hands(hole0 + board, hole1 + board)
            self._traverse(
                hole0=hole0,
                hole1=hole1,
                board=board,
                history="",
                street_hist="",
                street=0,
                acting=0,
                stack0=self.starting_stack - self.sb,
                stack1=self.starting_stack - self.bb,
                to_call=self.sb,
                raise_count=0,
                rp0=1.0,
                rp1=1.0,
                showdown_winner=showdown_winner,
            )
            self.iterations += 1
            if verbose and (i + 1) % log_interval == 0:
                pct = 100.0 * (i + 1) / n_iterations
                print(
                    f"  [{pct:5.1f}%] iter {i + 1:,}/{n_iterations:,}"
                    f"  |  infosets: {len(self.regrets):,}"
                )

    def get_average_strategy(self) -> CFRStrategy:
        """Extract the Nash-approximating average strategy."""
        avg: dict[str, list[float]] = {}
        for key, ssum in self.strategy_sum.items():
            total = sum(ssum)
            if total > 0:
                avg[key] = [s / total for s in ssum]
            else:
                avg[key] = [1.0 / N_ACTIONS] * N_ACTIONS
        return CFRStrategy(avg, iterations=self.iterations)

    # -- CFR traversal -----------------------------------------------------

    def _traverse(
        self,
        hole0: list[Card],
        hole1: list[Card],
        board: list[Card],
        history: str,
        street_hist: str,
        street: int,
        acting: int,
        stack0: float,
        stack1: float,
        to_call: float,
        raise_count: int,
        rp0: float,
        rp1: float,
        showdown_winner: int,
    ) -> float:
        """Recursive CFR. Returns EV for player 0."""
        acting_stack = stack0 if acting == 0 else stack1

        # Available actions for this decision point
        can_raise = (
            raise_count < self.MAX_RAISES
            and acting_stack > to_call + self.bb
        )
        can_bet = acting_stack > self.bb

        if to_call > 0:
            actions = [FOLD, CHECK_CALL] + ([RAISE_2_5X] if can_raise else [])
        else:
            actions = [CHECK_CALL] + ([BET_33, BET_75] if can_bet else [])

        hole = hole0 if acting == 0 else hole1
        bucket = self._get_bucket(acting, street, hole, board)
        key = f"{acting}|{street}|{bucket}|{history}"

        strategy = self._regret_match(key, actions)

        action_values = [0.0] * N_ACTIONS
        for a in actions:
            if a == FOLD:
                action_values[FOLD] = self._fold_ev(acting, stack0, stack1)
            else:
                result = self._apply(
                    a, acting, street, history, street_hist,
                    2.0 * self.starting_stack - stack0 - stack1,
                    stack0, stack1, to_call, raise_count,
                )
                if result[0] == "SHOWDOWN":
                    _, fs0, fs1 = result
                    action_values[a] = self._showdown_ev(showdown_winner, fs0, fs1)
                else:
                    nh, nsh, nst, na, ns0, ns1, ntc, nrc = result
                    new_rp0 = rp0 * strategy[a] if acting == 0 else rp0
                    new_rp1 = rp1 * strategy[a] if acting == 1 else rp1
                    action_values[a] = self._traverse(
                        hole0, hole1, board,
                        nh, nsh, nst, na, ns0, ns1, ntc, nrc,
                        new_rp0, new_rp1, showdown_winner,
                    )

        node_ev = sum(strategy[a] * action_values[a] for a in actions)

        rp_opp = rp1 if acting == 0 else rp0
        rp_me  = rp0 if acting == 0 else rp1
        for a in actions:
            self.regrets[key][a]      += rp_opp * (action_values[a] - node_ev)
            self.strategy_sum[key][a] += rp_me  * strategy[a]

        return node_ev

    def _apply(
        self,
        action: int,
        acting: int,
        street: int,
        history: str,
        street_hist: str,
        pot: float,
        stack0: float,
        stack1: float,
        to_call: float,
        raise_count: int,
    ) -> tuple:
        """Apply a non-fold action. Returns ("SHOWDOWN", s0, s1) or 8-tuple."""
        s0, s1 = stack0, stack1
        other = 1 - acting

        if action == CHECK_CALL:
            if to_call > 0:
                if acting == 0:
                    s0 -= to_call
                else:
                    s1 -= to_call
            new_history = history + _HIST_CHECK_CALL
            new_sh = street_hist + _HIST_CHECK_CALL

            street_over = (to_call > 0 and raise_count > 0) or (
                to_call == 0 and len(street_hist) > 0
            )
            if street_over:
                if street == 3:
                    return ("SHOWDOWN", s0, s1)
                return (new_history, "", street + 1, 1, s0, s1, 0.0, 0)
            else:
                return (new_history, new_sh, street, other, s0, s1, 0.0, raise_count)

        elif action in (BET_33, BET_75):
            frac = 0.33 if action == BET_33 else 0.75
            bet_amount = max(self.bb, frac * pot)
            if acting == 0:
                s0 -= bet_amount
            else:
                s1 -= bet_amount
            new_history = history + _HIST_BET
            new_sh = street_hist + _HIST_BET
            return (new_history, new_sh, street, other, s0, s1, bet_amount, raise_count + 1)

        else:  # RAISE_2_5X
            raise_increment = max(self.bb, to_call * 1.5)
            payment = to_call + raise_increment
            if acting == 0:
                s0 -= payment
            else:
                s1 -= payment
            new_history = history + _HIST_RAISE
            new_sh = street_hist + _HIST_RAISE
            return (new_history, new_sh, street, other, s0, s1, raise_increment, raise_count + 1)

    # -- helpers -----------------------------------------------------------

    def _regret_match(self, key: str, actions: list[int]) -> list[float]:
        """Regret matching: current strategy proportional to positive regrets."""
        reg = self.regrets[key]
        total = 0.0
        for a in actions:
            r = reg[a]
            if r > 0.0:
                total += r
        strategy = [0.0] * N_ACTIONS
        if total > 0.0:
            inv = 1.0 / total
            for a in actions:
                r = reg[a]
                strategy[a] = r * inv if r > 0.0 else 0.0
        else:
            uniform = 1.0 / len(actions)
            for a in actions:
                strategy[a] = uniform
        return strategy

    def _fold_ev(self, acting: int, stack0: float, stack1: float) -> float:
        if acting == 0:
            return stack0 - self.starting_stack
        return self.starting_stack - stack1

    def _showdown_ev(self, winner: int, stack0: float, stack1: float) -> float:
        if winner == 1:
            return self.starting_stack - stack1
        if winner == -1:
            return stack0 - self.starting_stack
        return (stack0 - stack1) / 2.0

    def _get_bucket(
        self,
        player: int,
        street: int,
        hole: list[Card],
        board: list[Card],
    ) -> int:
        key = (player, street)
        if key not in self._bucket_cache:
            if street == 0:
                self._bucket_cache[key] = preflop_bucket(hole)
            else:
                n_board = _BOARD_CARDS_PER_STREET[street]
                self._bucket_cache[key] = postflop_bucket(hole, board[:n_board])
        return self._bucket_cache[key]

    def _deal(self, rng: random.Random) -> tuple[list[Card], list[Card], list[Card]]:
        deck = Deck()
        deck.shuffle(seed=rng.randint(0, 2**31))
        hole0 = deck.deal_many(2)
        hole1 = deck.deal_many(2)
        board = deck.deal_many(5)
        return hole0, hole1, board
