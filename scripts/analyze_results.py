#!/usr/bin/env python3
"""
analyze_results.py -- Summarise and plot the latest tournament results.

Reads the most recent tournament CSV from outputs/tournaments/ and
prints summary tables. Optionally generates plots.

Usage:
    python scripts/analyze_results.py [--csv path/to/file.csv] [--plot]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from holdem.utils.io import TOURNAMENTS_DIR, load_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse tournament results")
    parser.add_argument("--csv",  default=None, help="Path to results CSV")
    parser.add_argument("--plot", action="store_true", help="Generate plots")
    args = parser.parse_args()

    # Find file
    if args.csv:
        csv_path = Path(args.csv)
    else:
        files = sorted(TOURNAMENTS_DIR.glob("tournament_*.csv"))
        if not files:
            print("No tournament results found. Run scripts/run_tournament.py first.")
            sys.exit(1)
        csv_path = files[-1]
        print(f"Loading: {csv_path}\n")

    rows = load_csv(csv_path)
    if not rows:
        print("CSV is empty.")
        sys.exit(1)

    # Aggregate by agent pair
    from collections import defaultdict
    pair_stats: dict[tuple, dict] = defaultdict(lambda: {"hands": 0, "chips0": 0, "chips1": 0})

    for row in rows:
        a0 = row.get("agent0", "seat0")
        a1 = row.get("agent1", "seat1")
        key = (a0, a1)
        pair_stats[key]["hands"] += 1
        try:
            pair_stats[key]["chips0"] += int(row.get("chips_won_0", 0))
            pair_stats[key]["chips1"] += int(row.get("chips_won_1", 0))
        except (ValueError, TypeError):
            pass

    print(f"{'Matchup':<35} {'Hands':>6} {'Seat0 chips':>12} {'Seat1 chips':>12}")
    print("-" * 70)
    for (a0, a1), s in sorted(pair_stats.items()):
        matchup = f"{a0} vs {a1}"
        print(f"{matchup:<35} {s['hands']:>6} {s['chips0']:>+12} {s['chips1']:>+12}")

    print(f"\nTotal rows: {len(rows)}")


if __name__ == "__main__":
    main()
