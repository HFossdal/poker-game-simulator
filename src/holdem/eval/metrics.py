"""
Aggregate metrics computed from match/tournament results.

All metrics are defined clearly with their meaning and limitations.

Statistical functions (bootstrap_ci, compare_agents, required_sample_size)
provide the uncertainty quantification needed for credible evaluation.
Poker outcomes have high variance; small samples produce wide intervals.
"""
from __future__ import annotations
from typing import Any, Callable, Optional

import numpy as np
from scipy import stats

from holdem.eval.match import HandResult, MatchResult


def compute_match_metrics(result: MatchResult) -> dict[str, Any]:
    """Compute aggregate metrics for both agents in a match."""
    hands = result.hands
    n = len(hands)
    if n == 0:
        return {}

    bb = result.config.big_blind

    def _agent_metrics(seat: int) -> dict[str, Any]:
        name = result.agent0_name if seat == 0 else result.agent1_name

        chips_per_hand = [
            h.chips_won_0 if seat == 0 else h.chips_won_1
            for h in hands
        ]
        total_chips = sum(chips_per_hand)
        cpn = total_chips / n
        bb100 = 100 * cpn / bb if bb > 0 else 0

        wins = sum(1 for h in hands if h.winner == seat)
        losses = sum(1 for h in hands if h.winner == (1 - seat))
        splits = sum(1 for h in hands if h.winner is None)
        showdowns = sum(1 for h in hands if h.reached_showdown)
        folds_by_opp = sum(
            1 for h in hands
            if h.winner == seat and not h.reached_showdown
        )

        vpip = [h.seat0_vpip if seat == 0 else h.seat1_vpip for h in hands]
        pfr  = [h.seat0_pfr  if seat == 0 else h.seat1_pfr  for h in hands]

        arr = np.array(chips_per_hand, dtype=float)
        chips_std = float(arr.std()) if n > 1 else 0.0
        bb100_std = chips_std * 100.0 / bb if bb > 0 else 0.0
        # Sharpe analog: risk-adjusted return (bb/100 per unit of bb/100 std dev)
        sharpe = round(bb100 / bb100_std, 3) if bb100_std > 0 else 0.0

        return {
            "agent":              name,
            "hands":              n,
            "total_chips":        total_chips,
            "chips_per_hand":     round(cpn, 3),
            "bb_100":             round(bb100, 2),
            "bb_100_std":         round(bb100_std, 2),
            "sharpe":             sharpe,
            "win_rate":           round(wins / n, 3),
            "loss_rate":          round(losses / n, 3),
            "split_rate":         round(splits / n, 3),
            "showdown_rate":      round(showdowns / n, 3),
            "fold_equity_rate":   round(folds_by_opp / n, 3),  # won without showdown
            "vpip":               round(sum(vpip) / n, 3),
            "pfr":                round(sum(pfr) / n, 3),
        }

    return {
        "seat0": _agent_metrics(0),
        "seat1": _agent_metrics(1),
    }


def chips_curve(result: MatchResult, seat: int) -> list[int]:
    """Running cumulative chips for a seat across hands."""
    cumulative = 0
    curve = []
    for h in result.hands:
        cumulative += h.chips_won_0 if seat == 0 else h.chips_won_1
        curve.append(cumulative)
    return curve


# -- statistical rigor ---------------------------------------------------------


def bootstrap_ci(
    data: list[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: Optional[int] = None,
) -> tuple[float, float]:
    """Bootstrap confidence interval for any statistic of a sample.

    Args:
        data:        Per-hand observations (e.g., chips won per hand).
        statistic:   Function applied to each resample. Default: mean.
        n_resamples: Bootstrap resamples. 10k is standard.
        confidence:  Interval level (0.95 = 95% CI).
        seed:        RNG seed for reproducibility.

    Returns:
        (lower, upper) bounds of the confidence interval.

    Note:
        Poker outcomes are high-variance. A 95% CI for bb/100 typically
        spans ?50 bb/100 over 1,000 hands. Use >=10,000 hands for
        meaningful estimates.
    """
    rng = np.random.default_rng(seed)
    arr = np.asarray(data, dtype=float)
    samples = np.array([
        statistic(rng.choice(arr, size=len(arr), replace=True))
        for _ in range(n_resamples)
    ])
    alpha = (1.0 - confidence) / 2.0
    lower = float(np.percentile(samples, 100 * alpha))
    upper = float(np.percentile(samples, 100 * (1 - alpha)))
    return lower, upper


def compare_agents(
    chips_a: list[int],
    chips_b: list[int],
) -> dict[str, Any]:
    """Mann-Whitney U test comparing per-hand chip outcomes of two agents.

    Uses a non-parametric test because poker chip outcomes are not normally
    distributed (heavy tails, large variance).

    Args:
        chips_a: Per-hand net chips for agent A.
        chips_b: Per-hand net chips for agent B.

    Returns:
        Dict with u_statistic, p_value, and significance flags.
        p_value < 0.05 -> statistically significant difference at 5% level.

    Note:
        Statistical significance requires hundreds of thousands of hands for
        close matchups (< 5 bb/100 edge). This test is most useful for
        confirming large observed edges or detecting outright domination.
    """
    u_stat, p_value = stats.mannwhitneyu(chips_a, chips_b, alternative="two-sided")
    return {
        "u_statistic":       float(u_stat),
        "p_value":           float(p_value),
        "n_hands_a":         len(chips_a),
        "n_hands_b":         len(chips_b),
        "significant_05":    bool(p_value < 0.05),
        "significant_01":    bool(p_value < 0.01),
    }


def required_sample_size(
    effect_size_bb100: float,
    per_hand_std_bb: float = 20.0,
    big_blind: float = 1.0,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Estimate hands needed to detect a given edge at specified power.

    Uses the standard two-sample t-test formula. Assumes per-hand chip
    outcomes are approximately symmetric with the given standard deviation.

    Args:
        effect_size_bb100: Edge to detect in bb/100 (e.g., 10.0 = 10 bb/100).
        per_hand_std_bb:   Per-hand std dev in big blinds. Default 20 is
                           a reasonable estimate for 100 BB stack HUNL.
                           Empirically this varies widely (10-80 BB/hand).
        big_blind:         Big blind size in chips.
        alpha:             Type I error rate (default 0.05).
        power:             Statistical power (default 0.80).

    Returns:
        Estimated number of hands per agent needed.

    Example:
        To detect a 10 bb/100 edge with 80% power (20 BB/hand std):
        >>> required_sample_size(10.0)  # ~628k hands
    """
    effect_chips_per_hand = effect_size_bb100 * big_blind / 100.0
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_power = stats.norm.ppf(power)
    # Two-sample t-test: n per group
    n = 2.0 * ((z_alpha + z_power) * per_hand_std_bb * big_blind / effect_chips_per_hand) ** 2
    return int(np.ceil(n))


def match_statistics(result: MatchResult, big_blind: float = None) -> dict[str, Any]:
    """Compute bb/100 with bootstrap 95% CI for both players in a match.

    Returns point estimates plus confidence intervals for the key metric
    (bb/100) to enable honest reporting of result uncertainty.
    """
    bb = big_blind or result.config.big_blind
    n = len(result.hands)
    if n == 0:
        return {}

    chips0 = [h.chips_won_0 for h in result.hands]
    chips1 = [h.chips_won_1 for h in result.hands]

    def _to_bb100(chip_list: list[int]) -> tuple[float, tuple[float, float]]:
        arr = np.array(chip_list, dtype=float)
        point = float(arr.mean()) * 100.0 / bb
        ci_chips = bootstrap_ci(chip_list, seed=0)
        ci_bb100 = (ci_chips[0] * 100.0 / bb, ci_chips[1] * 100.0 / bb)
        return point, ci_bb100

    bb100_0, ci_0 = _to_bb100(chips0)
    bb100_1, ci_1 = _to_bb100(chips1)

    sig = compare_agents(chips0, chips1)

    return {
        "n_hands": n,
        "seat0": {
            "agent":       result.agent0_name,
            "bb_100":      round(bb100_0, 2),
            "ci_95_lower": round(ci_0[0], 2),
            "ci_95_upper": round(ci_0[1], 2),
        },
        "seat1": {
            "agent":       result.agent1_name,
            "bb_100":      round(bb100_1, 2),
            "ci_95_lower": round(ci_1[0], 2),
            "ci_95_upper": round(ci_1[1], 2),
        },
        "hypothesis_test": sig,
        "recommended_hands_for_10bb_edge": required_sample_size(10.0, big_blind=bb),
    }


def exploit_scores(tournament_result: "TournamentResult") -> dict[str, dict]:
    """Empirical exploitability: for each agent, the highest bb/100 any single
    opponent achieves against it across the tournament.

    A high score means some opponent found a large edge -- the agent is
    exploitable.  A low score means no opponent could consistently beat it.

    This is not true game-theoretic exploitability (which requires computing
    the exact best response), but it is a practical, interpretable proxy.
    """
    from holdem.eval.tournament import TournamentResult  # avoid circular at module level
    bb = tournament_result.config.big_blind
    scores: dict[str, dict] = {
        name: {"max_opp_bb100": float("-inf"), "worst_opponent": ""}
        for name in tournament_result.agent_names
    }

    for mr in tournament_result.match_results:
        a0, a1 = mr.agent0_name, mr.agent1_name
        n = mr.n_hands
        bb100_a1_vs_a0 = 100 * (mr.chips_won_1 / n) / bb  # what a1 earned against a0
        bb100_a0_vs_a1 = 100 * (mr.chips_won_0 / n) / bb  # what a0 earned against a1

        if bb100_a1_vs_a0 > scores[a0]["max_opp_bb100"]:
            scores[a0]["max_opp_bb100"] = round(bb100_a1_vs_a0, 1)
            scores[a0]["worst_opponent"] = a1
        if bb100_a0_vs_a1 > scores[a1]["max_opp_bb100"]:
            scores[a1]["max_opp_bb100"] = round(bb100_a0_vs_a1, 1)
            scores[a1]["worst_opponent"] = a0

    return scores
