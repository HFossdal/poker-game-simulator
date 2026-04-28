"""
Game configuration: blind sizes, starting stacks, and related constants.
"""
from dataclasses import dataclass


@dataclass
class GameConfig:
    """Configuration for a heads-up Hold'em game."""
    small_blind: int = 1
    big_blind: int = 2
    starting_stack: int = 200  # 100 BB

    def __post_init__(self) -> None:
        if self.small_blind <= 0:
            raise ValueError("small_blind must be positive")
        if self.big_blind <= self.small_blind:
            raise ValueError("big_blind must exceed small_blind")
        if self.starting_stack < self.big_blind:
            raise ValueError("starting_stack must be at least big_blind")


DEFAULT_CONFIG = GameConfig()
