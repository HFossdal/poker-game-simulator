"""
File I/O utilities for hand histories and match results.
"""
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


OUTPUTS_DIR = Path(__file__).parent.parent.parent.parent / "outputs"
HAND_HISTORIES_DIR = OUTPUTS_DIR / "hand_histories"
MATCHES_DIR = OUTPUTS_DIR / "matches"
TOURNAMENTS_DIR = OUTPUTS_DIR / "tournaments"
PLOTS_DIR = OUTPUTS_DIR / "plots"


def ensure_output_dirs() -> None:
    """Create output directories if they don't exist."""
    for d in [HAND_HISTORIES_DIR, MATCHES_DIR, TOURNAMENTS_DIR, PLOTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def save_hand_history(history: dict[str, Any], path: Path | None = None) -> Path:
    """Save a hand history as JSON. Returns the written path."""
    ensure_output_dirs()
    if path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = HAND_HISTORIES_DIR / f"hand_{ts}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(history, f, indent=2)
    return path


def save_match_results(rows: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Save match results as CSV. Returns the written path."""
    ensure_output_dirs()
    if path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = MATCHES_DIR / f"match_{ts}.csv"
    if not rows:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_tournament_results(rows: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Save tournament results as CSV. Returns the written path."""
    ensure_output_dirs()
    if path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = TOURNAMENTS_DIR / f"tournament_{ts}.csv"
    if not rows:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_csv(path: Path) -> list[dict[str, Any]]:
    """Load a CSV file into a list of dicts."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
