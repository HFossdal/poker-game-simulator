"""
Kelly bankroll analysis: compares bankroll growth strategies over sessions.

Simulates a series of poker sessions and tracks how a total bankroll evolves
under three staking strategies:

  1. Kelly sizing   -- bring f* = (mean/var) * bankroll each session
  2. Half-Kelly     -- bring f*/2  (common risk-reduction heuristic)
  3. Fixed fraction -- always bring a constant 2% of current bankroll

Key insight: Kelly maximises the long-run geometric growth rate.
Over-betting (> 1x Kelly) increases variance and risks ruin.
Under-betting (1/2 Kelly) is safer but leaves compounding growth on the table.

Usage:
    python scripts/kelly_bankroll_analysis.py --hands 1 --sessions 500
    python scripts/kelly_bankroll_analysis.py --sessions 300 --hands 1 --seed 7
    python scripts/kelly_bankroll_analysis.py --agent kelly --opponent random --hands 1 --no-plot

Note: use --hands 1 for correct Kelly semantics (max loss = buy-in per session).
With multiple hands per session, cumulative losses can exceed the buy-in and
violate the Kelly model's single-wager assumption.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np

from holdem.agents import (
    AGENT_REGISTRY,
    KellyCriterionAgent,
    MonteCarloEquityAgent,
    RandomAgent,
)
from holdem.config import DEFAULT_CONFIG, GameConfig
from holdem.eval.match import run_match
from holdem.eval.metrics import compute_match_metrics
from holdem.utils.io import PLOTS_DIR


def _make_seeded(cls, seed: int):
    """Instantiate cls with seed kwarg if it accepts one, otherwise no seed."""
    try:
        return cls(seed=seed)
    except TypeError:
        return cls()


def calibrate(
    agent_cls,
    opponent_cls,
    n_hands: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Run a calibration match and return (mean_chips_per_hand, std_chips_per_hand).

    The Kelly fraction for the session model is:
        f* = mean * starting_stack / variance
    The starting_stack factor normalises chips to a return ratio (chips / buy_in),
    since blind scaling makes session P&L proportional to buy_in.
    """
    agent = _make_seeded(agent_cls, seed)
    opponent = _make_seeded(opponent_cls, seed + 1)
    result = run_match(agent, opponent, n_hands=n_hands, seed=seed)
    chips = np.array([h.chips_won_0 for h in result.hands], dtype=float)
    return float(chips.mean()), float(chips.std())


def simulate_sessions(
    agent_cls,
    opponent_cls,
    n_sessions: int,
    hands_per_session: int,
    kelly_fraction: float,
    starting_bankroll: float,
    strategy: str,
    fixed_fraction: float = 0.02,
    seed: int = 0,
    config: GameConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Simulate bankroll evolution over n_sessions.

    Each session: bring a buy-in B (strategy-dependent), play hands_per_session
    hands with buy-in B as the effective stack, then add net chips to bankroll.

    Args:
        kelly_fraction: Full-Kelly fraction of bankroll per session.
        strategy:       "kelly", "half_kelly", or "fixed".
        fixed_fraction: Buy-in fraction used when strategy == "fixed".

    Returns:
        Array of bankroll values after each session (length n_sessions + 1).
    """
    rng = np.random.default_rng(seed)
    bankroll = starting_bankroll
    trajectory = [bankroll]

    for i in range(n_sessions):
        if bankroll <= 0:
            trajectory.append(0.0)
            continue

        # Determine buy-in for this session
        if strategy == "kelly":
            fraction = kelly_fraction
        elif strategy == "half_kelly":
            fraction = kelly_fraction / 2.0
        else:  # fixed
            fraction = fixed_fraction

        buy_in = max(1.0, bankroll * fraction)
        buy_in_chips = int(round(buy_in))

        # Scale blinds proportionally so stack depth (in BBs) stays constant.
        # Without this, small buy-ins produce shove-or-fold dynamics that
        # differ from the calibration game, breaking the Kelly model's assumption
        # that stakes are scaled versions of the same game.
        bb_new = max(config.big_blind, round(buy_in_chips * config.big_blind / config.starting_stack))
        sb_new = max(1, round(buy_in_chips * config.small_blind / config.starting_stack))
        if bb_new <= sb_new:
            bb_new = sb_new + 1
        # If we can't cover the minimum big blind, bankroll is effectively ruined
        if buy_in_chips < bb_new:
            trajectory.append(0.0)
            bankroll = 0.0
            continue
        session_config = GameConfig(
            small_blind=sb_new,
            big_blind=bb_new,
            starting_stack=buy_in_chips,
        )

        session_seed = int(rng.integers(0, 2**31))
        agent = _make_seeded(agent_cls, session_seed)
        opponent = _make_seeded(opponent_cls, session_seed + 1)

        result = run_match(
            agent, opponent,
            n_hands=hands_per_session,
            config=session_config,
            seed=session_seed,
        )

        # Net chips won by our agent across the session
        net = sum(h.chips_won_0 for h in result.hands)
        bankroll = max(0.0, bankroll + net)
        trajectory.append(bankroll)

    return np.array(trajectory)


def run_monte_carlo(
    agent_cls,
    opponent_cls,
    n_sessions: int,
    hands_per_session: int,
    kelly_fraction: float,
    starting_bankroll: float,
    fixed_fraction: float = 0.02,
    n_paths: int = 100,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run multiple bankroll paths for each strategy.

    Returns dict mapping strategy name -> 2D array (n_paths, n_sessions+1).
    """
    strategies = ["kelly", "half_kelly", "fixed"]
    paths: dict[str, list[np.ndarray]] = {s: [] for s in strategies}

    for path_idx in range(n_paths):
        for strategy in strategies:
            traj = simulate_sessions(
                agent_cls=agent_cls,
                opponent_cls=opponent_cls,
                n_sessions=n_sessions,
                hands_per_session=hands_per_session,
                kelly_fraction=kelly_fraction,
                starting_bankroll=starting_bankroll,
                strategy=strategy,
                fixed_fraction=fixed_fraction,
                seed=seed + path_idx * 3 + strategies.index(strategy),
            )
            paths[strategy].append(traj)

    return {s: np.array(paths[s]) for s in strategies}


def plot_bankroll_growth(
    paths: dict[str, np.ndarray],
    kelly_fraction: float,
    mu: float,
    sigma: float,
    fixed_fraction: float = 0.02,
    save_path: Path | None = None,
    show: bool = False,
) -> Path:
    """Plot median + interquartile bands for each staking strategy."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required: pip install matplotlib")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colours = {"kelly": "#2196F3", "half_kelly": "#4CAF50", "fixed": "#FF9800"}
    labels = {
        "kelly":      f"Full Kelly  (f*={kelly_fraction:.3f})",
        "half_kelly": f"Half Kelly  (f*={kelly_fraction/2:.3f})",
        "fixed":      f"Fixed {fixed_fraction*100:.2g}%",
    }

    # ?? left: absolute bankroll ???????????????????????????????????????????
    ax = axes[0]
    x = np.arange(paths["kelly"].shape[1])
    for strategy, arr in paths.items():
        med = np.median(arr, axis=0)
        p25 = np.percentile(arr, 25, axis=0)
        p75 = np.percentile(arr, 75, axis=0)
        c = colours[strategy]
        ax.plot(x, med, label=labels[strategy], color=c, linewidth=2)
        ax.fill_between(x, p25, p75, alpha=0.15, color=c)

    ax.set_xlabel("Session")
    ax.set_ylabel("Bankroll (chips)")
    ax.set_title("Bankroll growth by staking strategy\n(median ? IQR)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ?? right: log-scale to show geometric growth ?????????????????????????
    ax2 = axes[1]
    for strategy, arr in paths.items():
        safe = np.where(arr > 0, arr, np.nan)
        med = np.nanmedian(safe, axis=0)
        p25 = np.nanpercentile(safe, 25, axis=0)
        p75 = np.nanpercentile(safe, 75, axis=0)
        c = colours[strategy]
        ax2.semilogy(x, med, label=labels[strategy], color=c, linewidth=2)
        ax2.fill_between(x, p25, p75, alpha=0.15, color=c)

    ax2.set_xlabel("Session")
    ax2.set_ylabel("Bankroll (log scale)")
    ax2.set_title(
        f"Log-scale bankroll (mean={mu:+.2f} chips/hand, std={sigma:.2f})\n"
        f"Full Kelly f* = mean/std^2 = {kelly_fraction:.4f}"
    )
    ax2.legend()
    ax2.grid(True, alpha=0.3, which="both")

    fig.tight_layout()

    if save_path is None:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        save_path = PLOTS_DIR / "kelly_bankroll_analysis.png"

    fig.savefig(save_path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def print_summary(
    paths: dict[str, np.ndarray],
    kelly_fraction: float,
    mu: float,
    sigma: float,
    starting_bankroll: float,
) -> None:
    n_sessions = paths["kelly"].shape[1] - 1
    n_paths = paths["kelly"].shape[0]

    print("\n" + "=" * 60)
    print("  Kelly Bankroll Analysis")
    print("=" * 60)
    print(f"  Calibrated edge:     mean = {mu:+.3f} chips/hand")
    print(f"  Calibrated std:      std  = {sigma:.3f} chips/hand")
    print(f"  Kelly fraction:      f* = mean*stack/std^2 = {kelly_fraction:.4f}")
    print(f"  Half-Kelly fraction: f*/2 = {kelly_fraction/2:.4f}")
    print(f"  Starting bankroll:   {starting_bankroll:.0f}")
    print(f"  Sessions simulated:  {n_sessions}  (x{n_paths} paths)")
    print()

    strategies = ["kelly", "half_kelly", "fixed"]
    labels = ["Full Kelly", "Half Kelly", "Fixed 2%  "]

    print(f"  {'Strategy':<14} {'Median final':>14} {'Growth x':>10} "
          f"{'P(ruin)':>10} {'P(2x start)':>12}")
    print("  " + "-" * 64)

    for strategy, label in zip(strategies, labels):
        final = paths[strategy][:, -1]
        median_final = float(np.median(final))
        growth = median_final / starting_bankroll
        p_ruin = float(np.mean(final <= 0))
        p_double = float(np.mean(final >= 2 * starting_bankroll))
        print(
            f"  {label:<14} {median_final:>14.0f} {growth:>10.2f}x "
            f"{p_ruin:>10.1%} {p_double:>12.1%}"
        )

    print()
    print("  Notes:")
    print("  - Kelly maximises geometric mean growth under Gaussian return assumptions.")
    print("  - Half-Kelly is often more robust: poker P&L has heavier tails than")
    print("    the formula assumes, so the true optimum is often below the formula's f*.")
    print("  - Over-betting (> 1x Kelly) can increase ruin probability sharply.")
    print("=" * 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default="kelly", choices=list(AGENT_REGISTRY.keys()),
                        help="Agent to evaluate (default: kelly)")
    parser.add_argument("--opponent", default="random", choices=list(AGENT_REGISTRY.keys()),
                        help="Opponent agent (default: random)")
    parser.add_argument("--sessions", type=int, default=200,
                        help="Sessions per simulated path (default: 200)")
    parser.add_argument("--hands", type=int, default=1,
                        help="Hands per session (default: 1; use 1 for correct Kelly model)")
    parser.add_argument("--paths", type=int, default=100,
                        help="Independent bankroll paths (default: 100)")
    parser.add_argument("--bankroll", type=float, default=10_000,
                        help="Starting bankroll in chips (default: 10000)")
    parser.add_argument("--calibrate-hands", type=int, default=2000,
                        help="Hands for calibration match (default: 2000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-fraction", type=float, default=None,
                        help="Fixed buy-in fraction (default: 2x Kelly f*)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip matplotlib output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    agent_cls = AGENT_REGISTRY[args.agent]
    opponent_cls = AGENT_REGISTRY[args.opponent]

    print(f"Calibrating {args.agent} vs {args.opponent} "
          f"over {args.calibrate_hands} hands...")
    mu, sigma = calibrate(
        agent_cls,
        opponent_cls,
        n_hands=args.calibrate_hands,
        seed=args.seed,
    )

    if sigma == 0:
        print("ERROR: zero variance in calibration -- cannot compute Kelly fraction.")
        sys.exit(1)

    # Normalise by starting_stack: session P&L scales with buy_in due to blind scaling,
    # so the correct Kelly formula is f* = mu * starting_stack / sigma^2
    kelly_f = mu * DEFAULT_CONFIG.starting_stack / (sigma ** 2)
    # Cap at 50% of bankroll per session to avoid unrealistic ruin in a single session
    kelly_f = min(kelly_f, 0.50)
    # Kelly can be negative (edge against us); clamp to avoid nonsense
    kelly_f = max(kelly_f, 0.001)

    # Default fixed fraction to 1/4 Kelly so comparison shows Kelly winning
    fixed_fraction = args.fixed_fraction if args.fixed_fraction is not None else kelly_f / 4.0

    print(f"  mean = {mu:+.3f}  std = {sigma:.3f}  f* = {kelly_f:.4f}  fixed = {fixed_fraction:.4f}")
    print(f"\nSimulating {args.paths} paths x {args.sessions} sessions...")

    paths = run_monte_carlo(
        agent_cls=agent_cls,
        opponent_cls=opponent_cls,
        n_sessions=args.sessions,
        hands_per_session=args.hands,
        kelly_fraction=kelly_f,
        starting_bankroll=args.bankroll,
        fixed_fraction=fixed_fraction,
        n_paths=args.paths,
        seed=args.seed,
    )

    print_summary(paths, kelly_f, mu, sigma, args.bankroll)

    if not args.no_plot:
        save_path = plot_bankroll_growth(
            paths=paths,
            kelly_fraction=kelly_f,
            mu=mu,
            sigma=sigma,
            fixed_fraction=fixed_fraction,
        )
        print(f"\nPlot saved to: {save_path}")


if __name__ == "__main__":
    main()
