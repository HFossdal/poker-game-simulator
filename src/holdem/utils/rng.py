"""
Seeded RNG utilities for reproducible simulation.

Usage:
    rng = make_rng(seed=42)
    rng.random()       # float in [0, 1)
    rng.randint(0, 5)  # int in [0, 5]
"""
import random
from typing import Optional


def make_rng(seed: Optional[int] = None) -> random.Random:
    """Return a seeded Random instance. If seed is None, uses system entropy."""
    return random.Random(seed)


def derive_seed(base: int, offset: int) -> int:
    """Derive a child seed from a base seed and an offset.

    Useful for generating per-hand seeds from a match-level seed without
    repeating the same seed.
    """
    return (base * 6364136223846793005 + offset) & 0xFFFF_FFFF_FFFF_FFFF
