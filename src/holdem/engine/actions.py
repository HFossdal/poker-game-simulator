"""
Action types for the engine and the abstract action set for agents.

Concrete actions carry exact chip amounts.
Abstract actions are a fixed vocabulary that agents use; they are
mapped to legal concrete actions by the action_abstraction module.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


class ActionType(Enum):
    FOLD   = "fold"
    CHECK  = "check"
    CALL   = "call"
    BET    = "bet"
    RAISE  = "raise"
    ALL_IN = "all_in"


@dataclass(frozen=True)
class Action:
    """A concrete engine action.

    For BET and RAISE, `amount` is the player's TOTAL street contribution
    after this action (i.e., the "raise to" amount, not the increment).
    For FOLD, CHECK, CALL, ALL_IN: amount is 0 (not used).
    """
    action_type: ActionType
    amount: int = 0

    def __str__(self) -> str:
        if self.action_type in (ActionType.BET, ActionType.RAISE):
            return f"{self.action_type.value}({self.amount})"
        return self.action_type.value

    def __repr__(self) -> str:
        return f"Action({self.action_type.value}, {self.amount})"


# Convenience constructors
def fold()          -> Action: return Action(ActionType.FOLD)
def check()         -> Action: return Action(ActionType.CHECK)
def call()          -> Action: return Action(ActionType.CALL)
def bet(amount: int)   -> Action: return Action(ActionType.BET, amount)
def raise_to(amount: int) -> Action: return Action(ActionType.RAISE, amount)
def all_in()        -> Action: return Action(ActionType.ALL_IN)


class AbstractAction(Enum):
    """
    Fixed action vocabulary for agents.

    These map to concrete actions via the action_abstraction module.
    Bet sizes are relative to the pot. Raise sizes are relative to the
    current bet.

    Abstract action -> Concrete mapping:
        FOLD       -> fold
        CHECK      -> check  (only when no bet to call)
        CALL       -> call   (exact amount to match current bet)
        BET_33     -> bet 33% of pot
        BET_75     -> bet 75% of pot
        BET_125    -> bet 125% of pot
        RAISE_2_5X -> raise to 2.5x current bet
        RAISE_4X   -> raise to 4x current bet
        ALL_IN     -> go all-in

    All sizes are clamped to [min_bet, stack] and rounded to integer chips.
    If a clamped size equals the stack, it becomes ALL_IN.
    """
    FOLD      = "fold"
    CHECK     = "check"
    CALL      = "call"
    BET_33    = "bet_33pct"
    BET_75    = "bet_75pct"
    BET_125   = "bet_125pct"
    RAISE_2_5X = "raise_2_5x"
    RAISE_4X  = "raise_4x"
    ALL_IN    = "all_in"
