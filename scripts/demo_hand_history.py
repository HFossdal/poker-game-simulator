#!/usr/bin/env python3
"""
demo_hand_history.py - Play one hand (agent vs agent) and print a full hand history.

Useful for verifying engine correctness visually.

Usage:
    python scripts/demo_hand_history.py [--seed 42] [--agent0 tag] [--agent1 monte_carlo]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from holdem.config import GameConfig
from holdem.agents import AGENT_REGISTRY
from holdem.engine.observation import make_observation
from holdem.engine.transition import start_hand, apply_action
from holdem.engine.history import ActionEvent, build_history
from holdem.engine.settlement import showdown_description
from holdem.utils.io import save_hand_history
from holdem.utils.formatting import cards_str, separator, BOLD, RESET, DIM


def build_agent(agent_key: str, seed: int | None):
    agent_cls = AGENT_REGISTRY[agent_key]
    try:
        return agent_cls(name=agent_key.upper(), seed=seed)
    except TypeError as exc:
        if "seed" not in str(exc):
            raise
        return agent_cls(name=agent_key.upper())


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo one hand with full trace")
    parser.add_argument("--agent0", default="tag", help="Seat 0 agent")
    parser.add_argument("--agent1", default="monte_carlo", help="Seat 1 agent")
    parser.add_argument("--seed", type=int, default=42, help="Deck seed")
    parser.add_argument("--stack", type=int, default=200, help="Starting stack")
    args = parser.parse_args()

    config = GameConfig(1, 2, args.stack)
    agent0 = build_agent(args.agent0, args.seed)
    agent1 = build_agent(args.agent1, args.seed + 1)
    agents = [agent0, agent1]
    names = [agent0.name, agent1.name]

    state = start_hand(config=config, dealer_seat=0, seed=args.seed)
    starting_stacks = list(state.stacks)
    events: list[ActionEvent] = []

    print()
    print(separator(60, "="))
    print(f"  {BOLD}Hand Demo{RESET}: {names[0]} (seat 0) vs {names[1]} (seat 1)")
    print(f"  Seed: {args.seed}  |  SB: {config.small_blind}  BB: {config.big_blind}  Stack: {config.starting_stack}")
    print(separator(60, "="))

    print(f"\n  {DIM}Dealer: seat 0  |  SB: seat 0  |  BB: seat 1{RESET}")
    print(f"  Seat 0 hole cards: {BOLD}{cards_str(state.hole_cards[0])}{RESET}")
    print(f"  Seat 1 hole cards: {BOLD}{cards_str(state.hole_cards[1])}{RESET}")
    print(f"  Starting stacks: {state.stacks[0]} / {state.stacks[1]}")
    print(f"  (Blinds posted: SB={config.small_blind}, BB={config.big_blind})")
    print()

    current_street = state.street

    while not state.is_terminal:
        if state.street != current_street:
            current_street = state.street
            board_s = cards_str(state.board) if state.board else "(none)"
            print(f"\n  {BOLD}--- {state.street.label()} ---{RESET}  Board: {board_s}")
            print(f"  Pot: {state.total_pot}  Stacks: {state.stacks[0]} / {state.stacks[1]}")

        actor = state.acting_player
        obs = make_observation(state, actor)
        action = agents[actor].act(obs)

        events.append(
            ActionEvent(
                street=state.street,
                seat=actor,
                action=action,
                stack_before=state.stacks[actor],
                pot_before=state.total_pot,
            )
        )

        print(
            f"  {names[actor]} (seat {actor}): {BOLD}{action}{RESET}  "
            f"{DIM}[stack={state.stacks[actor]}, to_call={state.to_call}]{RESET}"
        )

        apply_action(state, action)

    print()
    print(separator(60, "-"))
    print(showdown_description(state))
    print(f"  Final stacks: {state.stacks[0]} / {state.stacks[1]}")
    print(
        f"  Net chips: {state.stacks[0] - config.starting_stack:+d} / "
        f"{state.stacks[1] - config.starting_stack:+d}"
    )
    print(separator(60, "-"))

    hist = build_history(state, starting_stacks, events, agent_names=names)
    path = save_hand_history(hist.to_dict())
    print(f"\n  Hand history saved to: {path}")


if __name__ == "__main__":
    main()
