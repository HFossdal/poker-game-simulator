"""
RandomAgent: selects uniformly at random from all legal concrete actions.

Useful as a baseline and for stress-testing the engine.
"""
from __future__ import annotations
import random
from typing import Optional

from holdem.agents.base import Agent
from holdem.engine.actions import Action
from holdem.engine.observation import PlayerObservation


class RandomAgent(Agent):
    """Picks a uniformly random legal action each turn."""

    def __init__(self, name: str = "Random", seed: Optional[int] = None) -> None:
        super().__init__(name)
        self._rng = random.Random(seed)

    def act(self, obs: PlayerObservation) -> Action:
        return self._rng.choice(obs.legal_actions)
