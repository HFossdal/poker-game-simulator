"""
Summary statistics from match and tournament results.
"""
from __future__ import annotations
from collections import Counter
from typing import Any

from holdem.eval.match import MatchResult, HandResult


def action_frequency_summary(result: MatchResult, seat: int) -> dict[str, Any]:
    """Aggregate action-type frequencies for a given seat."""
    from collections import Counter
    counts: Counter = Counter()
    total = 0
    for hist in result.histories:
        for event in hist.events:
            if event.seat == seat:
                action_type = str(event.action).split("(")[0]
                counts[action_type] += 1
                total += 1

    return {
        "seat": seat,
        "agent": result.agent0_name if seat == 0 else result.agent1_name,
        "total_actions": total,
        "frequencies": {
            k: {"count": v, "pct": round(100 * v / total, 1) if total > 0 else 0.0}
            for k, v in counts.most_common()
        },
    }


def street_frequency_summary(result: MatchResult) -> dict[str, int]:
    """How many hands reached each street."""
    counts = Counter(h.street_reached for h in result.hands)
    return {
        "preflop": counts.get(0, 0),
        "flop":    counts.get(1, 0),
        "turn":    counts.get(2, 0),
        "river":   counts.get(3, 0),
    }


def action_summary_table(result: MatchResult) -> str:
    """Return a formatted action frequency table for both seats."""
    lines = [
        f"Action Frequency: {result.agent0_name} vs {result.agent1_name}",
        "",
    ]
    for seat in [0, 1]:
        name = result.agent0_name if seat == 0 else result.agent1_name
        summary = action_frequency_summary(result, seat)
        if not summary["frequencies"]:
            lines.append(f"  {name}: no recorded actions (save_histories=True required)")
            continue
        lines.append(f"  {name} (seat {seat}):")
        for k, v in summary["frequencies"].items():
            lines.append(f"    {k:<12} {v['count']:>6}  ({v['pct']:>5.1f}%)")
        lines.append("")
    return "\n".join(lines)
