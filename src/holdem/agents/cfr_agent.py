"""
CFRAgent: plays according to a strategy trained by CFR.

Action indices (must match trainer.py):
  0 = FOLD        1 = CHECK_CALL   2 = BET_33
  3 = BET_75      4 = RAISE_2_5X

Information set key format (must match trainer.py):
    "{seat}|{street}|{hand_bucket}|{full_action_history}"

History characters: F=fold, C=check/call, B=bet (any size), R=raise.

At each decision the agent:
  1. Reconstructs the compressed action history.
  2. Looks up the strategy table to get a length-5 probability vector.
  3. Filters to the actions that are actually legal right now.
  4. Renormalizes and samples.
  5. Maps the sampled index to a concrete engine action.
"""
from __future__ import annotations

import random
from typing import Optional

from holdem.agents.base import Agent
from holdem.agents.action_abstraction import pick_abstract
from holdem.cfr.abstraction import preflop_bucket, postflop_bucket
from holdem.cfr.strategy import CFRStrategy, N_ACTIONS
from holdem.engine.actions import Action, AbstractAction, ActionType
from holdem.engine.observation import PlayerObservation

FOLD       = 0
CHECK_CALL = 1
BET_33     = 2
BET_75     = 3
RAISE_2_5X = 4


class CFRAgent(Agent):
    """
    Agent that plays according to a CFR-trained strategy.

    Strategy must be pre-trained and loaded from disk:

        strategy = CFRStrategy.load("models/cfr_strategy.json")
        agent = CFRAgent(strategy)
    """

    def __init__(
        self,
        strategy: CFRStrategy,
        name: str = "CFR",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(name)
        self._strategy = strategy
        self._rng = random.Random(seed)
        self._hand_id: int = -1
        self._prev_street: int = -1
        self._history: str = ""
        self._street_start_idx: int = 0

    def reset(self) -> None:
        self._hand_id = -1
        self._prev_street = -1
        self._history = ""
        self._street_start_idx = 0

    def act(self, obs: PlayerObservation) -> Action:
        self._sync_history(obs)
        key = self._make_key(obs)
        probs = self._strategy.get_probs(key)

        available = self._available_actions(obs)

        weights = [max(0.0, probs[a]) for a in available]
        total = sum(weights)
        if total <= 0.0:
            weights = [1.0 / len(available)] * len(available)
        else:
            inv = 1.0 / total
            weights = [w * inv for w in weights]

        action_idx = self._rng.choices(available, weights=weights)[0]
        return self._to_action(action_idx, obs)

    # -- available actions -------------------------------------------------

    def _available_actions(self, obs: PlayerObservation) -> list[int]:
        """Which CFR action indices are legal in this observation."""
        legal_types = {a.action_type for a in obs.legal_actions}
        if obs.to_call > 0:
            avail = [FOLD, CHECK_CALL]
            if ActionType.RAISE in legal_types:
                avail.append(RAISE_2_5X)
        else:
            avail = [CHECK_CALL]
            if ActionType.BET in legal_types:
                avail += [BET_33, BET_75]
        return avail

    # -- key construction --------------------------------------------------

    def _make_key(self, obs: PlayerObservation) -> str:
        street = obs.street.value
        if street == 0:
            bucket = preflop_bucket(obs.hole_cards)
        else:
            bucket = postflop_bucket(obs.hole_cards, obs.board)
        return f"{obs.seat}|{street}|{bucket}|{self._history}"

    def _sync_history(self, obs: PlayerObservation) -> None:
        if obs.hand_id != self._hand_id:
            self._hand_id = obs.hand_id
            self._prev_street = obs.street.value
            self._history = ""
            self._street_start_idx = 0
            return

        if obs.street.value != self._prev_street:
            self._prev_street = obs.street.value
            self._street_start_idx = len(obs.action_history)

        current_street_actions = obs.action_history[self._street_start_idx:]
        prefix = self._history[: self._prefix_len(obs)]
        suffix = "".join(
            _compress(action_str) for _, action_str in current_street_actions
        )
        self._history = prefix + suffix

    def _prefix_len(self, obs: PlayerObservation) -> int:
        return len("".join(
            _compress(a) for _, a in obs.action_history[: self._street_start_idx]
        ))

    # -- action mapping ----------------------------------------------------

    def _to_action(self, action_idx: int, obs: PlayerObservation) -> Action:
        if action_idx == FOLD:
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.CHECK)
            return pick_abstract(obs, AbstractAction.FOLD)
        if action_idx == CHECK_CALL:
            if obs.to_call == 0:
                return pick_abstract(obs, AbstractAction.CHECK)
            return pick_abstract(obs, AbstractAction.CALL)
        if action_idx == BET_33:
            return pick_abstract(obs, AbstractAction.BET_33)
        if action_idx == BET_75:
            return pick_abstract(obs, AbstractAction.BET_75)
        if action_idx == RAISE_2_5X:
            return pick_abstract(obs, AbstractAction.RAISE_2_5X)
        # fallback
        if obs.to_call == 0:
            return pick_abstract(obs, AbstractAction.CHECK)
        return pick_abstract(obs, AbstractAction.CALL)


def _compress(action_str: str) -> str:
    """Map a concrete action string to a single history character."""
    if action_str in ("check", "call"):
        return "C"
    if action_str == "fold":
        return "F"
    token = action_str.split("(")[0].strip()
    if token == "bet":
        return "B"
    if token in ("raise", "all_in"):
        return "R"
    return "C"
