"""
Tournament runner: runs a round-robin tournament between multiple agents.

Every pair of agents plays a match. Results are aggregated into a
tournament table suitable for ranking and analysis.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

from holdem.config import GameConfig, DEFAULT_CONFIG
from holdem.agents.base import Agent
from holdem.eval.match import run_match, MatchResult


@dataclass
class TournamentResult:
    """Results of a round-robin tournament."""
    n_hands_per_match: int
    config: GameConfig
    agent_names: list[str]
    match_results: list[MatchResult] = field(default_factory=list)

    def leaderboard(self) -> list[dict]:
        """Return per-agent aggregate stats, sorted by chips/hand."""
        stats: dict[str, dict] = {
            name: {
                "agent": name,
                "matches": 0,
                "hands": 0,
                "total_chips": 0,
                "wins": 0,
                "losses": 0,
                "splits": 0,
            }
            for name in self.agent_names
        }

        for mr in self.match_results:
            n = mr.n_hands
            bb = self.config.big_blind

            for seat, name in [(0, mr.agent0_name), (1, mr.agent1_name)]:
                opp_seat = 1 - seat
                opp_name = mr.agent1_name if seat == 0 else mr.agent0_name
                s = stats[name]
                s["matches"] += 1
                s["hands"] += n
                chips = mr.chips_won_0 if seat == 0 else mr.chips_won_1
                s["total_chips"] += chips
                s["wins"] += mr.wins_0 if seat == 0 else mr.wins_1
                s["losses"] += mr.wins_1 if seat == 0 else mr.wins_0
                s["splits"] += mr.splits

        rows = []
        for name, s in stats.items():
            n = s["hands"]
            bb = self.config.big_blind
            cpn = s["total_chips"] / n if n > 0 else 0
            bb100 = 100 * cpn / bb if bb > 0 else 0
            rows.append({
                "agent":        name,
                "matches":      s["matches"],
                "hands":        n,
                "total_chips":  s["total_chips"],
                "chips_hand":   round(cpn, 2),
                "bb_100":       round(bb100, 1),
                "wins":         s["wins"],
                "losses":       s["losses"],
                "splits":       s["splits"],
            })

        rows.sort(key=lambda r: r["total_chips"], reverse=True)
        return rows

    def matchup_matrix(self) -> dict[tuple[str, str], int]:
        """Return net chips for each ordered pair (a, b): how many chips a won vs b."""
        matrix: dict[tuple[str, str], int] = {}
        for mr in self.match_results:
            a, b = mr.agent0_name, mr.agent1_name
            matrix[(a, b)] = mr.chips_won_0
            matrix[(b, a)] = mr.chips_won_1
        return matrix

    def summary(self) -> str:
        rows = self.leaderboard()
        lines = [
            f"Tournament -- {len(self.agent_names)} agents, "
            f"{self.n_hands_per_match} hands/match",
            "",
            f"  {'Agent':<22} {'Hands':>6} {'Chips':>8} {'chips/h':>8} {'bb/100':>7} {'W/L/S'}",
            "  " + "-" * 62,
        ]
        for r in rows:
            wls = f"{r['wins']}/{r['losses']}/{r['splits']}"
            lines.append(
                f"  {r['agent']:<22} {r['hands']:>6} {r['total_chips']:>+8} "
                f"{r['chips_hand']:>+8.1f} {r['bb_100']:>+7.1f}   {wls}"
            )
        return "\n".join(lines)


def run_tournament(
    agents: list[Agent],
    n_hands: int = 1000,
    config: GameConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> TournamentResult:
    """Run a round-robin tournament.

    Each pair of agents plays `n_hands` hands (with alternating dealer).

    Args:
        agents:   List of agents to pit against each other.
        n_hands:  Hands per matchup.
        config:   Game configuration.
        seed:     Base seed (each match gets a derived seed).
        verbose:  Print progress.
    """
    from holdem.utils.rng import make_rng, derive_seed as _derive

    result = TournamentResult(
        n_hands_per_match=n_hands,
        config=config,
        agent_names=[a.name for a in agents],
    )

    pairs = list(combinations(range(len(agents)), 2))
    total = len(pairs)

    rng = make_rng(seed)

    for match_idx, (i, j) in enumerate(pairs, start=1):
        a0, a1 = agents[i], agents[j]
        match_seed = _derive(rng.randint(0, 2**31), match_idx) if seed else None

        if verbose:
            print(f"  Match {match_idx}/{total}: {a0.name} vs {a1.name}")

        mr = run_match(
            agent0=a0,
            agent1=a1,
            n_hands=n_hands,
            config=config,
            seed=match_seed,
            verbose=False,
        )
        result.match_results.append(mr)

        if verbose:
            print(f"    {mr.summary().splitlines()[1].strip()}")
            print(f"    {mr.summary().splitlines()[2].strip()}")

    return result
