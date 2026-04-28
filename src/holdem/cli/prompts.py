"""
CLI input: prompt the human player for a legal action.
"""
from __future__ import annotations

from holdem.engine.actions import Action
from holdem.engine.observation import PlayerObservation
from holdem.cli.render import render_observation, render_legal_actions


def get_human_action(obs: PlayerObservation) -> Action:
    """Present legal actions and return the human's chosen action.

    Loops until valid input is received.
    """
    render_observation(obs)
    render_legal_actions(obs)

    while True:
        try:
            raw = input("  Enter action number: ").strip()
            idx = int(raw) - 1
            if 0 <= idx < len(obs.legal_actions):
                chosen = obs.legal_actions[idx]
                print(f"  You chose: {chosen}")
                print()
                return chosen
            print(f"  Please enter a number between 1 and {len(obs.legal_actions)}.")
        except (ValueError, EOFError):
            print("  Invalid input. Enter the action number.")
        except KeyboardInterrupt:
            print("\n  (Interrupted -- folding)")
            # Return fold as fallback
            from holdem.engine.actions import fold, ActionType
            for a in obs.legal_actions:
                if a.action_type == ActionType.FOLD:
                    return a
            return obs.legal_actions[0]


def ask_continue() -> bool:
    """Ask if the user wants to play another hand."""
    while True:
        try:
            raw = input("  Play another hand? [y/n]: ").strip().lower()
            if raw in ("y", "yes", ""):
                return True
            if raw in ("n", "no", "q", "quit"):
                return False
            print("  Enter y or n.")
        except (EOFError, KeyboardInterrupt):
            return False


def choose_agent() -> str:
    """Ask the user which agent to play against. Returns a registry key."""
    from holdem.agents import AGENT_REGISTRY
    keys = list(AGENT_REGISTRY.keys())

    print("\n  Available agents:")
    for i, k in enumerate(keys, start=1):
        name = AGENT_REGISTRY[k].__name__
        print(f"    {i}. {k:15}  ({name})")
    print()

    while True:
        try:
            raw = input("  Choose agent [1]: ").strip()
            if raw == "":
                return keys[0]
            try:
                idx = int(raw) - 1
                if 0 <= idx < len(keys):
                    return keys[idx]
            except ValueError:
                if raw in keys:
                    return raw
            print(f"  Enter a number 1-{len(keys)} or an agent name.")
        except (EOFError, KeyboardInterrupt):
            return keys[0]


def choose_n_hands(default: int = 20) -> int:
    """Ask for number of hands to play."""
    while True:
        try:
            raw = input(f"  Number of hands [{default}]: ").strip()
            if raw == "":
                return default
            n = int(raw)
            if n > 0:
                return n
            print("  Enter a positive integer.")
        except ValueError:
            print("  Enter a positive integer.")
        except (EOFError, KeyboardInterrupt):
            return default
