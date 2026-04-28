"""
Engine package: cards, hand evaluation, game state, rules, transitions.

Primary public API:
    start_hand(config, dealer_seat, stacks, seed, hand_id) -> GameState
    apply_action(state, action) -> GameState
    legal_actions(state) -> list[Action]
    make_observation(state, seat) -> PlayerObservation
"""
from holdem.engine.cards import Card, Rank, Suit
from holdem.engine.deck import Deck
from holdem.engine.hand_eval import best_hand, hand_category, compare_hands
from holdem.engine.actions import Action, ActionType, AbstractAction
from holdem.engine.state import GameState
from holdem.engine.rules import legal_actions, legal_abstract_actions, pot_odds
from holdem.engine.observation import PlayerObservation, make_observation
from holdem.engine.transition import start_hand, apply_action
from holdem.engine.settlement import resolve_showdown, showdown_description
from holdem.engine.history import HandHistory, ActionEvent, build_history

__all__ = [
    "Card", "Rank", "Suit", "Deck",
    "best_hand", "hand_category", "compare_hands",
    "Action", "ActionType", "AbstractAction",
    "GameState",
    "legal_actions", "legal_abstract_actions", "pot_odds",
    "PlayerObservation", "make_observation",
    "start_hand", "apply_action",
    "resolve_showdown", "showdown_description",
    "HandHistory", "ActionEvent", "build_history",
]
