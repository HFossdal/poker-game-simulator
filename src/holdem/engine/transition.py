"""
State transitions: start_hand() and apply_action().

start_hand() initialises a fresh GameState for one hand.
apply_action() applies one legal action and advances the state.

Both functions mutate the GameState in place and return it for chaining.
Callers that need to preserve history should deepcopy before calling.

Key heads-up rules enforced here:
  - Dealer == button == SB; posts small blind first.
  - Non-dealer == BB; posts big blind.
  - Preflop action order: SB first, then BB.
  - Postflop action order: non-dealer (BB) first, then dealer.
  - BB gets the "option" preflop: if SB only calls, BB may raise.
"""
from __future__ import annotations
from typing import Optional

from holdem.config import GameConfig, DEFAULT_CONFIG
from holdem.types import Street
from holdem.engine.cards import Card
from holdem.engine.deck import Deck
from holdem.engine.actions import Action, ActionType
from holdem.engine.state import GameState
from holdem.engine.rules import (
    call_amount, all_in_total, min_raise_to,
    street_betting_complete,
)
from holdem.engine.settlement import resolve_showdown


# -- hand initialisation ---------------------------------------------------


def start_hand(
    config: GameConfig = DEFAULT_CONFIG,
    dealer_seat: int = 0,
    stacks: Optional[list[int]] = None,
    seed: Optional[int] = None,
    hand_id: int = 0,
) -> GameState:
    """Initialise a new hand.

    Deals hole cards, posts blinds, and sets up preflop action.

    Args:
        config:      Game configuration (blinds, starting stack).
        dealer_seat: Which seat (0 or 1) is the button/SB this hand.
        stacks:      [seat0_stack, seat1_stack] before blinds.
                     Defaults to [config.starting_stack] * 2.
        seed:        Deck shuffle seed (None -> random).
        hand_id:     Identifier used for logging.
    """
    if stacks is None:
        stacks = [config.starting_stack, config.starting_stack]
    stacks = list(stacks)  # copy

    deck = Deck()
    deck.shuffle(seed=seed)

    # Deal hole cards: each player gets 2 cards, alternating (standard)
    hole_cards: list[list[Card]] = [
        [deck.deal(), deck.deal()],
        [deck.deal(), deck.deal()],
    ]

    sb = dealer_seat
    bb = 1 - dealer_seat

    # Post blinds (capped at stack size)
    sb_post = min(config.small_blind, stacks[sb])
    bb_post = min(config.big_blind, stacks[bb])
    stacks[sb] -= sb_post
    stacks[bb] -= bb_post

    all_in_flags = [stacks[0] == 0, stacks[1] == 0]

    # street_contributions indexed by SEAT, not by SB/BB order
    sc = [0, 0]
    sc[sb] = sb_post
    sc[bb] = bb_post

    state = GameState(
        hand_id=hand_id,
        seed=seed,
        config=config,
        dealer_seat=dealer_seat,
        hole_cards=hole_cards,
        board=[],
        deck=deck,
        stacks=stacks,
        pot=0,
        street_contributions=sc,
        current_bet=bb_post,
        last_raise_size=config.big_blind,
        street=Street.PREFLOP,
        acting_player=sb,  # SB acts first preflop
        has_acted=[False, False],  # blinds are forced, not voluntary actions
        all_in=all_in_flags,
        is_terminal=False,
        winner=None,
        action_history=[],
    )

    # Edge: if blind posting already puts both all-in, fast-forward to showdown
    if all(all_in_flags) or street_betting_complete(state):
        _finish_hand(state)

    return state


# -- action application ----------------------------------------------------


def apply_action(state: GameState, action: Action) -> GameState:
    """Apply a legal action to the state (mutates in place).

    Raises ValueError for illegal actions.
    After applying, advances to next street or terminal as needed.
    """
    if state.is_terminal:
        raise ValueError("Cannot apply action to a terminal state")

    actor = state.acting_player
    _validate(state, action)
    state.action_history.append((actor, action))

    t = action.action_type

    if t == ActionType.FOLD:
        _apply_fold(state, actor)
    elif t == ActionType.CHECK:
        _apply_check(state, actor)
    elif t == ActionType.CALL:
        _apply_call(state, actor)
    elif t == ActionType.BET:
        _apply_bet(state, actor, action.amount)
    elif t == ActionType.RAISE:
        _apply_raise(state, actor, action.amount)
    elif t == ActionType.ALL_IN:
        _apply_all_in(state, actor)
    else:
        raise ValueError(f"Unknown action type: {t}")

    if not state.is_terminal:
        _advance(state)

    return state


# -- action appliers -------------------------------------------------------


def _apply_fold(state: GameState, actor: int) -> None:
    winner = 1 - actor
    total = state.pot + sum(state.street_contributions)
    state.stacks[winner] += total
    state.pot = 0
    state.street_contributions = [0, 0]
    state.is_terminal = True
    state.winner = winner


def _apply_check(state: GameState, actor: int) -> None:
    state.has_acted[actor] = True


def _apply_call(state: GameState, actor: int) -> None:
    amount = call_amount(state)
    actual = min(amount, state.stacks[actor])
    state.stacks[actor] -= actual
    state.street_contributions[actor] += actual
    state.has_acted[actor] = True
    if state.stacks[actor] == 0:
        state.all_in[actor] = True


def _apply_bet(state: GameState, actor: int, total_amount: int) -> None:
    """Open the betting. total_amount is the player's new street contribution."""
    added = total_amount - state.street_contributions[actor]
    state.stacks[actor] -= added
    state.street_contributions[actor] = total_amount
    state.last_raise_size = total_amount  # first bet = full size increment
    state.current_bet = total_amount
    # Reset: other player must now respond
    state.has_acted = [False, False]
    state.has_acted[actor] = True
    if state.stacks[actor] == 0:
        state.all_in[actor] = True


def _apply_raise(state: GameState, actor: int, total_amount: int) -> None:
    """Raise to total_amount (player's total street contribution after this action)."""
    added = total_amount - state.street_contributions[actor]
    state.stacks[actor] -= added
    state.last_raise_size = total_amount - state.current_bet
    state.street_contributions[actor] = total_amount
    state.current_bet = total_amount
    # Reset: other player must respond
    state.has_acted = [False, False]
    state.has_acted[actor] = True
    if state.stacks[actor] == 0:
        state.all_in[actor] = True


def _apply_all_in(state: GameState, actor: int) -> None:
    """Go all-in. May be a call (for less) or a raise (for more)."""
    ai_total = all_in_total(state)
    added = state.stacks[actor]
    state.stacks[actor] = 0
    state.street_contributions[actor] += added
    state.all_in[actor] = True

    if ai_total > state.current_bet:
        # This is a raise
        state.last_raise_size = ai_total - state.current_bet
        state.current_bet = ai_total
        # Reset: other player must respond
        state.has_acted = [False, False]
        state.has_acted[actor] = True
    else:
        # Call-less (for less than current bet): not a re-opening raise
        state.has_acted[actor] = True


# -- street / hand advancement ---------------------------------------------


def _advance(state: GameState) -> None:
    """After a non-fold action: check if street is done and advance."""
    if not street_betting_complete(state):
        # Next player's turn
        state.acting_player = 1 - state.acting_player
        return

    # Street is over
    _close_street(state)

    if state.is_terminal:
        return

    next_street = Street(state.street.value + 1)
    if next_street > Street.RIVER:
        # Should not happen -- river completion is caught in _close_street
        _finish_hand(state)
        return

    _open_street(state, next_street)


def _close_street(state: GameState) -> None:
    """Move street contributions into pot. Handle all-in run-out."""
    # Return excess chips if one player went all-in for less
    c = state.street_contributions
    if any(state.all_in) and c[0] != c[1]:
        excess_seat = 0 if c[0] > c[1] else 1
        excess = abs(c[0] - c[1])
        state.stacks[excess_seat] += excess
        state.street_contributions[excess_seat] -= excess

    state.pot += sum(state.street_contributions)
    state.street_contributions = [0, 0]

    if state.street == Street.RIVER or all(state.all_in):
        _finish_hand(state)


def _open_street(state: GameState, street: Street) -> None:
    """Deal board cards and reset betting for the new street."""
    state.street = street
    state.current_bet = 0
    state.last_raise_size = state.config.big_blind
    state.has_acted = [False, False]

    if street == Street.FLOP:
        state.board.extend(state.deck.deal_many(3))
    elif street in (Street.TURN, Street.RIVER):
        state.board.append(state.deck.deal())

    # Postflop: non-dealer (BB) acts first
    state.acting_player = state.non_dealer_seat

    # If one player is all-in, the other also can't bet -- skip to next street
    if any(state.all_in):
        # No more betting; fast-forward through remaining streets
        _close_street(state)
        if not state.is_terminal:
            next_s = Street(state.street.value + 1)
            if next_s <= Street.RIVER:
                _open_street(state, next_s)


def _finish_hand(state: GameState) -> None:
    """Run out any remaining board cards and resolve the showdown."""
    # Deal remaining community cards if board is incomplete
    while len(state.board) < 5:
        if state.deck.remaining == 0:
            break
        if len(state.board) == 0:
            state.board.extend(state.deck.deal_many(3))
        else:
            state.board.append(state.deck.deal())

    resolve_showdown(state)


# -- validation ------------------------------------------------------------


def _validate(state: GameState, action: Action) -> None:
    """Raise ValueError if the action is not currently legal."""
    from holdem.engine.rules import legal_actions
    legal = legal_actions(state)
    t = action.action_type

    # Check action type is available
    legal_types = {a.action_type for a in legal}
    if t not in legal_types:
        raise ValueError(
            f"Action {action} is not legal. Legal types: {legal_types}"
        )

    actor = state.acting_player
    contrib = state.street_contributions[actor]

    if t == ActionType.BET:
        if action.amount <= 0:
            raise ValueError(f"Bet amount must be positive, got {action.amount}")
        # Check it matches one of the bet options or is the all-in amount
        legal_amounts = {a.amount for a in legal if a.action_type == ActionType.BET}
        if action.amount not in legal_amounts:
            raise ValueError(
                f"Bet amount {action.amount} is not in legal options {legal_amounts}"
            )

    if t == ActionType.RAISE:
        if action.amount <= state.current_bet:
            raise ValueError(
                f"Raise-to amount {action.amount} must exceed current bet {state.current_bet}"
            )
        if action.amount - contrib > state.stacks[actor]:
            raise ValueError(
                f"Raise-to {action.amount} exceeds stack "
                f"(contrib={contrib}, stack={state.stacks[actor]})"
            )
        mr = min_raise_to(state)
        ai = all_in_total(state)
        if action.amount < mr and action.amount != ai:
            raise ValueError(
                f"Raise {action.amount} is below min raise {mr} and not all-in {ai}"
            )
