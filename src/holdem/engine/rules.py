"""
Legal action generation and betting utilities.

This module answers: "what can the acting player do right now?"

It also provides pot-odds and bet-sizing helpers used by agents.

No game state is mutated here.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from holdem.engine.actions import (
    Action, ActionType, AbstractAction,
    fold, check, call, bet, raise_to, all_in,
)

if TYPE_CHECKING:
    from holdem.engine.state import GameState


# -- betting math ----------------------------------------------------------


def call_amount(state: "GameState") -> int:
    """Chips the acting player needs to add to match current_bet."""
    return max(0, state.current_bet - state.street_contributions[state.acting_player])


def min_bet(state: "GameState") -> int:
    """Minimum opening bet size (no prior bet this street)."""
    return state.config.big_blind


def min_raise_to(state: "GameState") -> int:
    """Minimum total street commitment for a raise.

    A raise must be at least: current_bet + last_raise_size.
    Capped at the player's total available chips.
    """
    return state.current_bet + state.last_raise_size


def effective_stack(state: "GameState") -> int:
    """How many chips the acting player has available (stack only)."""
    return state.stacks[state.acting_player]


def all_in_total(state: "GameState") -> int:
    """Total street commitment if acting player goes all-in."""
    return state.street_contributions[state.acting_player] + state.stacks[state.acting_player]


def pot_odds(state: "GameState") -> float:
    """Pot odds fraction: call_amount / (total_pot + call_amount).

    Returns 0.0 if there's nothing to call.
    This is the fraction of the final pot that the call represents.
    """
    c = call_amount(state)
    if c == 0:
        return 0.0
    return c / (state.total_pot + c)


def pot_bet_size(state: "GameState", fraction: float) -> int:
    """Bet size as a fraction of the current total pot, rounded to int.

    Clamped to [min_bet, stack]. If result == stack, caller should use all-in.
    """
    raw = max(1, int(round(state.total_pot * fraction)))
    raw = max(raw, min_bet(state))
    raw = min(raw, effective_stack(state))
    return raw


def raise_to_size(state: "GameState", multiplier: float) -> int:
    """Raise-to amount as a multiplier of current_bet.

    Result is the total street commitment (not the added amount).
    Clamped to [min_raise_to, all_in_total].
    """
    raw = max(1, int(round(state.current_bet * multiplier)))
    raw = max(raw, min_raise_to(state))
    raw = min(raw, all_in_total(state))
    return raw


# -- legal action generation -----------------------------------------------


def legal_actions(state: "GameState") -> list[Action]:
    """Return all legal concrete actions for the acting player.

    For bet/raise amounts, we return a discrete representative set
    (33%, 75%, 125% of pot; 2.5x and 4x raise) plus all-in.
    The engine is no-limit, so this list is not exhaustive -- any amount
    in the valid range is legal -- but it covers the action abstraction
    vocabulary that agents use.

    Players can always fold (even if check is available) or go all-in.
    """
    if state.is_terminal:
        return []

    actor = state.acting_player
    stack = state.stacks[actor]
    to_c  = call_amount(state)
    actions: list[Action] = []

    # -- always available -----------------------------------------------
    actions.append(fold())

    # -- check or call -------------------------------------------------
    if to_c == 0:
        actions.append(check())
    else:
        if stack > 0:
            if stack < to_c:
                # Stack too small to cover the full call; must go all-in
                actions.append(all_in())
            else:
                # stack >= to_c: a normal call (may empty the stack, which
                # _apply_call handles by setting all_in=True, but the
                # action type remains CALL)
                actions.append(call())

    # -- bets / raises -------------------------------------------------
    if stack == 0:
        # Already all-in from blind edge case
        return actions

    if to_c == 0:
        # No bet yet this street: can open bet
        _add_bet_options(state, actions)
    else:
        # There is a bet to respond to: can raise
        _add_raise_options(state, actions)

    # All-in is always a distinct option if not already there
    ai = all_in()
    if ai not in actions:
        actions.append(ai)

    return actions


def _add_bet_options(state: "GameState", actions: list[Action]) -> None:
    """Add discrete bet-size options when opening the betting.

    action.amount is the player's *total street contribution* after the bet,
    consistent with _apply_bet's expectation.  The display subtracts the
    existing contribution to show the chips actually added.
    """
    actor = state.acting_player
    contrib = state.street_contributions[actor]
    stack = effective_stack(state)
    seen: set[int] = set()

    for frac in (0.33, 0.75, 1.25):
        added = pot_bet_size(state, frac)
        added = min(added, stack)
        if added not in seen:
            seen.add(added)
            if added < stack:
                actions.append(bet(contrib + added))
            # If size == stack, covered by all-in


def _add_raise_options(state: "GameState", actions: list[Action]) -> None:
    """Add discrete raise-to options when responding to a bet."""
    stack = effective_stack(state)
    contrib = state.street_contributions[state.acting_player]
    ai_total = contrib + stack  # absolute cap
    mr = min_raise_to(state)
    seen: set[int] = set()

    for mult in (2.5, 4.0):
        size = raise_to_size(state, mult)
        size = max(size, mr)
        size = min(size, ai_total)
        if size not in seen:
            seen.add(size)
            if size < ai_total:
                actions.append(raise_to(size))
            # If size == ai_total, covered by all-in


def legal_abstract_actions(state: "GameState") -> list[AbstractAction]:
    """Return which abstract actions are available for the acting player.

    This is used by the action_abstraction module to filter the agent's
    abstract action vocabulary to only valid choices.
    """
    concrete = legal_actions(state)
    types = {a.action_type for a in concrete}
    result: list[AbstractAction] = []

    if ActionType.FOLD in types:
        result.append(AbstractAction.FOLD)
    if ActionType.CHECK in types:
        result.append(AbstractAction.CHECK)
    if ActionType.CALL in types:
        result.append(AbstractAction.CALL)
    if ActionType.BET in types:
        result += [AbstractAction.BET_33, AbstractAction.BET_75, AbstractAction.BET_125]
    if ActionType.RAISE in types:
        result += [AbstractAction.RAISE_2_5X, AbstractAction.RAISE_4X]
    if ActionType.ALL_IN in types:
        result.append(AbstractAction.ALL_IN)

    return result


# -- street completion check -----------------------------------------------


def street_betting_complete(state: "GameState") -> bool:
    """Return True if no further betting is possible this street.

    The street is complete when:
    1. Both players are all-in, OR
    2. One player is all-in and the other has responded, OR
    3. Both players have voluntarily acted since the last bet/raise
       AND their contributions are equal.
    """
    if state.is_terminal:
        return False

    a0, a1 = state.all_in
    h0, h1 = state.has_acted
    c0, c1 = state.street_contributions

    # Both all-in: no more action
    if a0 and a1:
        return True

    # One all-in, other has responded
    if a0 and h1:
        return True
    if a1 and h0:
        return True

    # Normal: both acted and contributions equal
    if h0 and h1 and c0 == c1:
        return True

    return False
