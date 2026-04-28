"""
Display helpers for cards, boards, and game state summaries.
"""
from typing import Sequence


# ANSI color codes (disabled on Windows if not supported)
RESET = "\033[0m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
WHITE = "\033[37m"
DIM = "\033[2m"


def card_str(card: object) -> str:
    """Format a card with color: red for hearts/diamonds, white for clubs/spades."""
    s = str(card)
    suit_char = s[-1].lower()
    if suit_char in ("h", "d"):
        return f"{RED}{s}{RESET}"
    return s


def cards_str(cards: Sequence[object]) -> str:
    """Format a list of cards with spacing."""
    return " ".join(card_str(c) for c in cards)


def hidden_cards(n: int = 2) -> str:
    """Placeholder for hidden opponent cards."""
    return " ".join(["??"] * n)


def chips(amount: int) -> str:
    """Format a chip amount."""
    return str(amount)


def separator(width: int = 50, char: str = "-") -> str:
    return char * width


def header(title: str, width: int = 50) -> str:
    pad = max(0, width - len(title) - 2)
    left = pad // 2
    right = pad - left
    return f"{'=' * left} {BOLD}{title}{RESET} {'=' * right}"


def pct(num: float, denom: float) -> str:
    """Format a percentage, returns '0.0%' on zero denom."""
    if denom == 0:
        return "0.0%"
    return f"{100 * num / denom:.1f}%"
