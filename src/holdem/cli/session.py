"""
Human play session: orchestrates a multi-hand game between a human
and an agent, saving hand histories and tracking the score.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional

from holdem.config import GameConfig, DEFAULT_CONFIG
from holdem.agents.base import Agent
from holdem.engine.observation import make_observation
from holdem.engine.transition import start_hand, apply_action
from holdem.engine.history import ActionEvent, build_history
from holdem.utils.io import save_hand_history
from holdem.utils.formatting import BOLD, RESET, GREEN, RED, DIM
from holdem.cli.render import render_state, render_action_taken, render_hand_result, render_street_change, format_action
from holdem.cli.prompts import get_human_action


def run_session(
    agent: Agent,
    n_hands: int = 20,
    config: GameConfig = DEFAULT_CONFIG,
    human_seat: int = 0,
    seed: Optional[int] = None,
    save_histories: bool = True,
) -> dict:
    """Run a human-vs-agent session.

    Args:
        agent:          The agent to play against.
        n_hands:        Number of hands to play.
        config:         Game configuration (blinds, starting stack).
        human_seat:     Human player's seat (0 or 1).
        seed:           Base seed for reproducibility (None -> random).
        save_histories: Whether to save hand histories to disk.

    Returns:
        Summary dict: hands played, chips won/lost, etc.
    """
    from holdem.utils.rng import make_rng, derive_seed
    rng = make_rng(seed)

    human_net = 0  # cumulative chips won (positive) or lost (negative)
    hands_won = 0
    hands_lost = 0
    hands_split = 0

    agent_seat = 1 - human_seat
    dealer = human_seat  # human starts on the button

    print()
    print(f"  {BOLD}HoldemLab -- Human vs {agent.name}{RESET}")
    print(f"  Config: SB={config.small_blind}, BB={config.big_blind}, "
          f"Stack={config.starting_stack}")
    print(f"  Playing {n_hands} hands.\n")

    for hand_num in range(1, n_hands + 1):
        hand_seed = derive_seed(rng.randint(0, 2**31), hand_num) if seed else None
        stacks = [config.starting_stack, config.starting_stack]

        state = start_hand(
            config=config,
            dealer_seat=dealer,
            stacks=stacks,
            seed=hand_seed,
            hand_id=hand_num,
        )

        starting_stacks = list(state.stacks)
        events: list[ActionEvent] = []
        agent.reset()

        print(f"  {DIM}--- Hand {hand_num}/{n_hands}  "
              f"(you are {'BTN/SB' if human_seat == dealer else 'BB'}) ---{RESET}")

        # If the opponent acts first (human is BB), show the initial state
        # before any opponent actions so the hand context is visible.
        if state.acting_player != human_seat:
            render_state(state, human_seat)

        # Play the hand
        while not state.is_terminal:
            actor = state.acting_player
            prev_street = state.street

            if actor == human_seat:
                render_state(state, human_seat)
                obs = make_observation(state, actor)
                action = get_human_action(obs)
            else:
                obs = make_observation(state, actor)
                action = agent.act(obs)
                print(f"  {agent.name}: {BOLD}{format_action(action, obs)}{RESET}")

            # Record event before applying
            events.append(ActionEvent(
                street=state.street,
                seat=actor,
                action=action,
                stack_before=state.stacks[actor],
                pot_before=state.total_pot,
            ))

            apply_action(state, action)

            # If the street advanced and the opponent still acts next, show a
            # brief street banner so it's clear what street they're acting on.
            if (
                not state.is_terminal
                and state.street != prev_street
                and state.acting_player != human_seat
            ):
                render_street_change(state)

        # Hand over
        render_hand_result(state, human_seat, agent.name, starting_stack=config.starting_stack)

        # Track results
        human_result = state.stacks[human_seat] - config.starting_stack
        human_net += human_result
        if state.winner == human_seat:
            hands_won += 1
        elif state.winner == agent_seat:
            hands_lost += 1
        else:
            hands_split += 1

        net_str = f"+{human_result}" if human_result >= 0 else str(human_result)
        print(f"  Hand result: {net_str} chips  |  Running: {human_net:+d}")
        print()

        # Save history
        if save_histories:
            hist = build_history(
                state, starting_stacks, events,
                agent_names=["Human" if s == human_seat else agent.name for s in [0, 1]],
            )
            save_hand_history(hist.to_dict())

        # Alternate dealer
        dealer = 1 - dealer

    # Session summary
    print()
    print(f"  {BOLD}Session complete -- {n_hands} hands{RESET}")
    print(f"  Net chips: {human_net:+d}")
    print(f"  Win/Loss/Split: {hands_won}/{hands_lost}/{hands_split}")

    return {
        "hands": n_hands,
        "net_chips": human_net,
        "wins": hands_won,
        "losses": hands_lost,
        "splits": hands_split,
    }
