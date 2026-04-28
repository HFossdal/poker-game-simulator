"""
Reporting: format match and tournament results into readable tables.
"""
from __future__ import annotations

from holdem.eval.match import MatchResult
from holdem.eval.metrics import compute_match_metrics, match_statistics, exploit_scores
from holdem.eval.tournament import TournamentResult


def match_report(result: MatchResult) -> str:
    """Return a human-readable multi-line match report."""
    metrics = compute_match_metrics(result)
    lines = [
        f"Match Report: {result.agent0_name} vs {result.agent1_name}",
        f"  Hands: {result.n_hands}  |  "
        f"Config: SB={result.config.small_blind}, BB={result.config.big_blind}, "
        f"Stack={result.config.starting_stack}",
        "",
        f"  {'Metric':<22} {'Seat 0 (' + result.agent0_name[:10] + ')':<24} "
        f"{'Seat 1 (' + result.agent1_name[:10] + ')'}",
        "  " + "-" * 64,
    ]

    field_labels = [
        ("total_chips", "Total chips"),
        ("chips_per_hand", "Chips/hand"),
        ("bb_100", "bb/100"),
        ("bb_100_std", "bb/100 std"),
        ("sharpe", "Sharpe (bb/std)"),
        ("win_rate", "Win rate"),
        ("showdown_rate", "Showdown rate"),
        ("fold_equity_rate", "Won without SD"),
        ("vpip", "VPIP"),
        ("pfr", "PFR"),
    ]

    for key, label in field_labels:
        v0 = metrics["seat0"].get(key, "-")
        v1 = metrics["seat1"].get(key, "-")
        lines.append(f"  {label:<22} {str(v0):<24} {str(v1)}")

    return "\n".join(lines)


def tournament_report(result: TournamentResult) -> str:
    """Return the tournament leaderboard plus exploitability table."""
    lines = [result.summary(), ""]

    scores = exploit_scores(result)
    rows = sorted(scores.items(), key=lambda kv: kv[1]["max_opp_bb100"])
    lines.append("  Exploitability  (max bb/100 any single opponent achieved)")
    lines.append("  " + "-" * 54)
    lines.append(f"  {'Agent':<22} {'Max opp bb/100':>14}  {'Worst opponent'}")
    lines.append("  " + "-" * 54)
    for name, s in rows:
        lines.append(
            f"  {name:<22} {s['max_opp_bb100']:>+14.1f}  {s['worst_opponent']}"
        )
    lines.append("")
    lines.append("  Lower is better -- closer to unexploitable.")
    return "\n".join(lines)


def match_report_with_ci(result: MatchResult) -> str:
    """Match report with bootstrap 95% confidence intervals on bb/100.

    This is the statistically honest version of match_report(). The CI
    quantifies how much the observed edge could plausibly vary due to
    sample variance. Wide CIs over short samples are expected.
    """
    stats = match_statistics(result)
    if not stats:
        return "No hands played."

    s0 = stats["seat0"]
    s1 = stats["seat1"]
    ht = stats["hypothesis_test"]

    lines = [
        f"Match Report (with 95% CI): {result.agent0_name} vs {result.agent1_name}",
        f"  Hands: {stats['n_hands']:,}  |  "
        f"Config: SB={result.config.small_blind}, BB={result.config.big_blind}, "
        f"Stack={result.config.starting_stack}",
        "",
        f"  {'Metric':<28} {'Seat 0 (' + result.agent0_name[:10] + ')':<30} "
        f"{'Seat 1 (' + result.agent1_name[:10] + ')'}",
        "  " + "-" * 80,
        f"  {'bb/100 (point estimate)':<28} {s0['bb_100']:<30} {s1['bb_100']}",
        f"  {'95% CI lower':<28} {s0['ci_95_lower']:<30} {s1['ci_95_lower']}",
        f"  {'95% CI upper':<28} {s0['ci_95_upper']:<30} {s1['ci_95_upper']}",
        "",
        f"  Hypothesis test (Mann-Whitney U):  p = {ht['p_value']:.4f}"
        + ("  ** significant at 5%" if ht["significant_05"] else "  (not significant)"),
        f"  Hands needed to detect 10 bb/100 edge: "
        f"{stats['recommended_hands_for_10bb_edge']:,}",
    ]

    # Append standard metrics below
    lines.append("")
    lines.append(match_report(result))
    return "\n".join(lines)


def matchup_matrix_report(result: TournamentResult) -> str:
    """Print a net-chips matrix: rows = agent, cols = opponent."""
    names = result.agent_names
    matrix = result.matchup_matrix()
    col_w = max(10, max(len(n) for n in names) + 2)
    row_w = max(10, max(len(n) for n in names) + 2)

    header = " " * row_w + "".join(f"{n:>{col_w}}" for n in names)
    lines = [header, " " * row_w + "-" * (col_w * len(names))]

    for row_name in names:
        row = f"{row_name:<{row_w}}"
        for col_name in names:
            if row_name == col_name:
                row += f"{'-':>{col_w}}"
            else:
                v = matrix.get((row_name, col_name), 0)
                row += f"{v:>+{col_w}}"
        lines.append(row)

    return "Net chips matrix (row agent vs column agent):\n" + "\n".join(lines)
