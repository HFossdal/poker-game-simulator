"""Evaluation package: match runner, tournament, metrics, reporting."""
from holdem.eval.match import run_match, MatchResult, HandResult
from holdem.eval.tournament import run_tournament, TournamentResult
from holdem.eval.metrics import compute_match_metrics, chips_curve
from holdem.eval.reporting import match_report, tournament_report, matchup_matrix_report

__all__ = [
    "run_match", "MatchResult", "HandResult",
    "run_tournament", "TournamentResult",
    "compute_match_metrics", "chips_curve",
    "match_report", "tournament_report", "matchup_matrix_report",
]
