"""
Abstract base class for all agents.

Every agent implements one method: act(observation) -> Action.
Agents may optionally implement reset() for hands that carry state
across decisions (e.g., an opponent-model agent).
"""
from __future__ import annotations
from abc import ABC, abstractmethod

from holdem.engine.actions import Action
from holdem.engine.observation import PlayerObservation


class Agent(ABC):
    """Base class for all poker agents."""

    def __init__(self, name: str = "Agent") -> None:
        self.name = name

    @abstractmethod
    def act(self, obs: PlayerObservation) -> Action:
        """Choose an action given a player observation.

        The returned action must be in obs.legal_actions.
        """

    def reset(self) -> None:
        """Called at the start of each new hand. Override if needed."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
