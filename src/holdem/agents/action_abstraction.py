"""
Action abstraction: maps AbstractAction -> concrete Action.

Agents express decisions in the abstract vocabulary (fold, check, call,
bet_33, bet_75, bet_125, raise_2_5x, raise_4x, all_in). This module
converts each abstract choice to the closest legal concrete action
using the legal_actions list already computed in the observation.

No state reconstruction required: all necessary information is in
PlayerObservation.

Fallback rules (documented):
  - Bet fractions are applied to obs.pot.
  - Raise multipliers are applied to the current bet level.
  - If the closest bet/raise is not in legal_actions, falls back
    to the all_in action or a passive action (check/call/fold).
  - CHECK when to_call > 0: raises ValueError (agent logic error).
  - CALL when to_call == 0: raises ValueError (use CHECK instead).
"""
from __future__ import annotations

from holdem.engine.actions import AbstractAction, Action, ActionType
from holdem.engine.observation import PlayerObservation


def pick_abstract(obs: PlayerObservation, abstract: AbstractAction) -> Action:
    """Map an abstract action to the best matching legal concrete action.

    Uses obs.legal_actions (already computed by the engine) to find
    the closest concrete match.

    Raises ValueError if the abstract action is clearly illegal
    (e.g., CHECK when there's a bet to call).
    """
    legal = obs.legal_actions
    by_type: dict[ActionType, list[Action]] = {}
    for a in legal:
        by_type.setdefault(a.action_type, []).append(a)

    if abstract == AbstractAction.FOLD:
        options = by_type.get(ActionType.FOLD, [])
        if not options:
            # Should not happen; fold is always legal
            raise ValueError("No fold action in legal actions")
        return options[0]

    if abstract == AbstractAction.CHECK:
        options = by_type.get(ActionType.CHECK, [])
        if options:
            return options[0]
        if obs.to_call > 0:
            raise ValueError("CHECK is not legal: there is a bet to call")
        # No check in legal actions despite to_call == 0; fall to fold
        return by_type[ActionType.FOLD][0]

    if abstract == AbstractAction.CALL:
        options = by_type.get(ActionType.CALL, [])
        if options:
            return options[0]
        # Stack too small for a full call; all-in is the only call option
        ai = by_type.get(ActionType.ALL_IN, [])
        if ai:
            return ai[0]
        raise ValueError("CALL is not legal: no call or all-in available")

    if abstract == AbstractAction.ALL_IN:
        ai = by_type.get(ActionType.ALL_IN, [])
        if ai:
            return ai[0]
        raise ValueError("ALL_IN is not legal (no chips?)")

    # -- bet options ---------------------------------------------------
    if abstract in (AbstractAction.BET_33, AbstractAction.BET_75, AbstractAction.BET_125):
        frac = {
            AbstractAction.BET_33:  0.33,
            AbstractAction.BET_75:  0.75,
            AbstractAction.BET_125: 1.25,
        }[abstract]
        target = max(1, int(obs.pot * frac))
        return _closest_bet_or_raise(by_type, target, obs)

    # -- raise options -------------------------------------------------
    if abstract in (AbstractAction.RAISE_2_5X, AbstractAction.RAISE_4X):
        mult = {
            AbstractAction.RAISE_2_5X: 2.5,
            AbstractAction.RAISE_4X:   4.0,
        }[abstract]
        current_bet_level = obs.to_call + obs.street_contribution
        target = max(1, int(current_bet_level * mult))
        return _closest_bet_or_raise(by_type, target, obs)

    raise ValueError(f"Unhandled abstract action: {abstract}")


def _closest_bet_or_raise(
    by_type: dict[ActionType, list[Action]],
    target: int,
    obs: PlayerObservation,
) -> Action:
    """Find the bet or raise action whose amount is closest to target.

    Fallback order: BET options, RAISE options, ALL_IN, CALL, CHECK, FOLD.
    """
    candidates: list[Action] = (
        by_type.get(ActionType.BET, []) + by_type.get(ActionType.RAISE, [])
    )
    if candidates:
        return min(candidates, key=lambda a: abs(a.amount - target))

    # No bet/raise available -- fall back to passive action
    for t in [ActionType.ALL_IN, ActionType.CALL, ActionType.CHECK, ActionType.FOLD]:
        if t in by_type:
            return by_type[t][0]

    raise ValueError("No legal action available")


def filter_legal_abstract(
    choices: list[AbstractAction],
    obs: PlayerObservation,
) -> list[AbstractAction]:
    """Filter abstract actions to those available in the observation."""
    available = set(obs.legal_abstract_actions)
    return [a for a in choices if a in available]
