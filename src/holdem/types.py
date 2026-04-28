"""
Shared type aliases and the Street enum.
"""
from enum import IntEnum


class Street(IntEnum):
    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3

    def label(self) -> str:
        return self.name.capitalize()
