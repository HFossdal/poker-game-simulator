"""
Match runner: plays a series of hands between two agents.

Each hand uses a fresh starting stack so results are independent.
The dealer alternates each hand to balance positional advantage.

Returns a MatchResult with per-hand data for downstream analysis.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from holdem.config import GameConfig, DEFAULT_CONFIG
from holdem.agents.base import Agent
from holdem.engine.actions import ActionType
from holdem.engine.observation import make_observation
from holdem.engine.transition import start_hand, apply_action
from holdem.engine.history import ActionEvent, build_history, HandHistory
from holdem.utils.rng import make_rng, derive_seed


@dataclass
class HandResult:
    """Per-hand result record."""
    hand_id: int
    seed: Optional[int]
    dealer_seat: int
    winner: Optional[int]       # seat, or None for split
    chips_won_0: int             # net chips for seat 0 (starting_stack delta)
    chips_won_1: int
    n_actions: int
    reached_showdown: bool
    street_reached: int          # 0=preflop, 1=flop, 2=turn, 3=river
    seat0_vpip: bool             # voluntarily put chips in preflop
    seat1_vpip: bool
    seat0_pfr: bool              # preflop raised
    seat1_pfr: bool

    def to_dict(self) -> dict:
        return {
            "hand_id":          self.hand_id,
            "seed":             self.seed,
            "dealer_seat":      self.dealer_seat,
            "winner":           self.winner if self.winner is not None else "split",
            "chips_won_0":      self.chips_won_0,
            "chips_won_1":      self.chips_won_1,
            "n_actions":        self.n_actions,
            "reached_showdown": int(self.reached_showdown),
            "street_reached":   self.street_reached,
            "seat0_vpip":       int(self.seat0_vpip),
            "seat1_vpip":       int(self.seat1_vpip),
            "seat0_pfr":        int(self.seat0_pfr),
            "seat1_pfr":        int(self.seat1_pfr),
        }


@dataclass
class MatchResult:
    """Aggregated result of a full match."""
    agent0_name: str
    agent1_name: str
    n_hands: int
    config: GameConfig
    hands: list[HandResult] = field(default_factory=list)
    histories: list[HandHistory] = field(default_factory=list)

    @property
    def chips_won_0(self) -> int:
        return sum(h.chips_won_0 for h in self.hands)

    @property
    def chips_won_1(self) -> int:
        return sum(h.chips_won_1 for h in self.hands)

    @property
    def wins_0(self) -> int:
        return sum(1 for h in self.hands if h.winner == 0)

    @property
    def wins_1(self) -> int:
        return sum(1 for h in self.hands if h.winner == 1)

    @property
    def splits(self) -> int:
        return sum(1 for h in self.hands if h.winner is None)

    def to_rows(self) -> list[dict]:
        return [h.to_dict() for h in self.hands]

    def summary(self) -> str:
        bb = self.config.big_blind
        cpn0 = self.chips_won_0 / self.n_hands if self.n_hands > 0 else 0
        cpn1 = self.chips_won_1 / self.n_hands if self.n_hands > 0 else 0
        bb100_0 = 100 * cpn0 / bb if bb > 0 else 0
        bb100_1 = 100 * cpn1 / bb if bb > 0 else 0
        return (
            f"Match: {self.agent0_name} vs {self.agent1_name}  ({self.n_hands} hands)\n"
            f"  {self.agent0_name}: {self.chips_won_0:+d} chips  "
            f"({cpn0:+.2f}/hand, {bb100_0:+.1f} bb/100)\n"
            f"  {self.agent1_name}: {self.chips_won_1:+d} chips  "
            f"({cpn1:+.2f}/hand, {bb100_1:+.1f} bb/100)\n"
            f"  Wins: {self.wins_0} / {self.wins_1}  Splits: {self.splits}"
        )


def run_match(
    agent0: Agent,
    agent1: Agent,
    n_hands: int = 1000,
    config: GameConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
    save_histories: bool = False,
    verbose: bool = False,
) -> MatchResult:
    """Run a match between agent0 and agent1.

    Args:
        agent0, agent1: The competing agents (seat 0, seat 1).
        n_hands:        Number of hands to play.
        config:         Game configuration.
        seed:           Base seed for reproducibility.
        save_histories: Whether to store full HandHistory objects in result.
        verbose:        Print progress every 100 hands.
    """
    rng = make_rng(seed)
    result = MatchResult(
        agent0_name=agent0.name,
        agent1_name=agent1.name,
        n_hands=n_hands,
        config=config,
    )
    agents = [agent0, agent1]
    dealer = 0

    for hand_num in range(1, n_hands + 1):
        hand_seed = derive_seed(rng.randint(0, 2**31), hand_num) if seed else None

        state = start_hand(
            config=config,
            dealer_seat=dealer,
            stacks=[config.starting_stack, config.starting_stack],
            seed=hand_seed,
            hand_id=hand_num,
        )

        starting_stacks = list(state.stacks)
        events: list[ActionEvent] = []
        for a in agents:
            a.reset()

        vpip = [False, False]
        pfr  = [False, False]
        preflop_done = False

        while not state.is_terminal:
            actor = state.acting_player
            obs = make_observation(state, actor)
            action = agents[actor].act(obs)

            # Track VPIP / PFR before applying
            from holdem.types import Street
            from holdem.engine.actions import ActionType
            if state.street == Street.PREFLOP and not preflop_done:
                t = action.action_type
                if t in (ActionType.CALL, ActionType.BET, ActionType.RAISE, ActionType.ALL_IN):
                    vpip[actor] = True
                if t in (ActionType.BET, ActionType.RAISE, ActionType.ALL_IN):
                    pfr[actor] = True

            events.append(ActionEvent(
                street=state.street,
                seat=actor,
                action=action,
                stack_before=state.stacks[actor],
                pot_before=state.total_pot,
            ))

            apply_action(state, action)

            if state.street.value > 0:
                preflop_done = True

        chips_0 = state.stacks[0] - config.starting_stack
        chips_1 = state.stacks[1] - config.starting_stack

        hand_result = HandResult(
            hand_id=hand_num,
            seed=hand_seed,
            dealer_seat=dealer,
            winner=state.winner,
            chips_won_0=chips_0,
            chips_won_1=chips_1,
            n_actions=len(events),
            reached_showdown=(
                len(state.board) == 5
                and bool(state.action_history)
                and state.action_history[-1][1].action_type != ActionType.FOLD
            ),
            street_reached=state.street.value,
            seat0_vpip=vpip[0],
            seat1_vpip=vpip[1],
            seat0_pfr=pfr[0],
            seat1_pfr=pfr[1],
        )
        result.hands.append(hand_result)

        if save_histories:
            hist = build_history(
                state, starting_stacks, events,
                agent_names=[agent0.name, agent1.name],
            )
            result.histories.append(hist)

        if verbose and hand_num % 100 == 0:
            print(f"  Hand {hand_num}/{n_hands} complete")

        dealer = 1 - dealer

    return result
