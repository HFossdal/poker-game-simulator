"""
Plotting utilities for match and tournament analysis.

Requires matplotlib. Plots are saved to outputs/plots/.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional

from holdem.eval.match import MatchResult
from holdem.eval.metrics import chips_curve
from holdem.eval.tournament import TournamentResult
from holdem.utils.io import PLOTS_DIR


def plot_chips_curve(
    result: MatchResult,
    path: Optional[Path] = None,
    show: bool = False,
) -> Path:
    """Plot cumulative chips over hands for both agents."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required for plotting: pip install matplotlib")

    curve0 = chips_curve(result, 0)
    curve1 = chips_curve(result, 1)
    x = list(range(1, len(curve0) + 1))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, curve0, label=result.agent0_name, linewidth=1.5)
    ax.plot(x, curve1, label=result.agent1_name, linewidth=1.5)
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Hand")
    ax.set_ylabel("Cumulative chips")
    ax.set_title(f"Chips curve: {result.agent0_name} vs {result.agent1_name}")
    ax.legend()
    fig.tight_layout()

    if path is None:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        path = PLOTS_DIR / f"chips_{result.agent0_name}_vs_{result.agent1_name}.png"

    fig.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_matchup_matrix(
    result: TournamentResult,
    path: Optional[Path] = None,
    show: bool = False,
) -> Path:
    """Plot a heatmap of the net-chips matchup matrix."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        raise ImportError("matplotlib and numpy required: pip install matplotlib numpy")

    names = result.agent_names
    matrix = result.matchup_matrix()
    n = len(names)
    data = np.zeros((n, n))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                data[i, j] = matrix.get((a, b), 0)

    fig, ax = plt.subplots(figsize=(max(6, n), max(5, n - 1)))
    im = ax.imshow(data, cmap="RdYlGn")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)

    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f"{int(data[i, j]):+d}", ha="center", va="center",
                        fontsize=9, color="black")

    ax.set_title("Net chips (row agent vs column agent)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    if path is None:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        path = PLOTS_DIR / "matchup_matrix.png"

    fig.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
    return path
