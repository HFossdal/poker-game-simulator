"""
PassiveCallingAgent: never bets or raises; calls or checks whenever possible.

Models a "calling station" -- a common weak-passive baseline.
Will go all-in when forced (no fold option on a short stack).
"""
from __future__ import annotations

from holdem.agents.base import Agent
from holdem.engine.actions import Action, ActionType, check, call, fold, all_in
from holdem.engine.observation import PlayerObservation


class PassiveCallingAgent(Agent):
    """Checks or calls every hand; never initiates aggression."""

    def __init__(self, name: str = "Passive") -> None:
        super().__init__(name)

    def act(self, obs: PlayerObservation) -> Action:
        types = {a.action_type for a in obs.legal_actions}

        if ActionType.CHECK in types:
            return check()
        if ActionType.CALL in types:
            return call()
        if ActionType.ALL_IN in types:
            # Stack too small to call normally; go all-in
            return all_in()
        return fold()
