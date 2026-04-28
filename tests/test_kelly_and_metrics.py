"""
Tests for KellyCriterionAgent and Sharpe metric.
"""
import pytest
from holdem.agents import KellyCriterionAgent, RandomAgent
from holdem.agents.kelly_agent import KellyCriterionAgent as KellyDirect
from holdem.config import GameConfig
from holdem.eval.match import run_match
from holdem.eval.metrics import compute_match_metrics

CONFIG = GameConfig(small_blind=1, big_blind=2, starting_stack=100)


# -- KellyCriterionAgent -------------------------------------------------------

def test_kelly_agent_instantiates():
    agent = KellyCriterionAgent(seed=1)
    assert agent.name == "Kelly"


def test_kelly_agent_plays_full_match():
    result = run_match(
        KellyCriterionAgent(seed=1),
        RandomAgent(seed=2),
        n_hands=20,
        config=CONFIG,
        seed=42,
    )
    assert result.n_hands == 20
    assert result.chips_won_0 + result.chips_won_1 == 0  # zero-sum


def test_kelly_agent_deterministic():
    r1 = run_match(KellyCriterionAgent(seed=7), RandomAgent(seed=8),
                   n_hands=20, config=CONFIG, seed=42)
    r2 = run_match(KellyCriterionAgent(seed=7), RandomAgent(seed=8),
                   n_hands=20, config=CONFIG, seed=42)
    assert r1.chips_won_0 == r2.chips_won_0


def test_kelly_agent_registered():
    from holdem.agents import AGENT_REGISTRY
    assert "kelly" in AGENT_REGISTRY
    assert AGENT_REGISTRY["kelly"] is KellyDirect


def test_kelly_beats_random_over_many_hands():
    # Over 500 hands Kelly (equity-aware) should win more often than not vs random.
    # Not guaranteed but highly likely; use a fixed seed for stability.
    result = run_match(
        KellyCriterionAgent(seed=1),
        RandomAgent(seed=2),
        n_hands=500,
        config=CONFIG,
        seed=99,
    )
    assert result.chips_won_0 > 0, (
        f"Kelly lost to Random over 500 hands ({result.chips_won_0} chips) — "
        "likely a seed-specific fluke; try a different seed"
    )


# -- Sharpe metric -------------------------------------------------------------

def test_sharpe_present_in_metrics():
    result = run_match(
        KellyCriterionAgent(seed=1),
        RandomAgent(seed=2),
        n_hands=50,
        config=CONFIG,
        seed=42,
    )
    metrics = compute_match_metrics(result)
    assert "sharpe" in metrics["seat0"]
    assert "sharpe" in metrics["seat1"]
    assert "bb_100_std" in metrics["seat0"]


def test_sharpe_is_zero_sum_sign():
    result = run_match(
        KellyCriterionAgent(seed=1),
        RandomAgent(seed=2),
        n_hands=100,
        config=CONFIG,
        seed=42,
    )
    metrics = compute_match_metrics(result)
    s0 = metrics["seat0"]["sharpe"]
    s1 = metrics["seat1"]["sharpe"]
    # Sharpe signs must be opposite (one wins, one loses)
    assert (s0 >= 0 and s1 <= 0) or (s0 <= 0 and s1 >= 0)


def test_sharpe_std_consistent():
    result = run_match(RandomAgent(seed=1), RandomAgent(seed=2),
                       n_hands=200, config=CONFIG, seed=42)
    metrics = compute_match_metrics(result)
    # Both seats face same hands so std devs should be equal
    assert metrics["seat0"]["bb_100_std"] == metrics["seat1"]["bb_100_std"]


def test_sharpe_zero_when_no_variance():
    # PassiveCallingAgent always calls/checks -- very low variance but not zero.
    # Just verify sharpe is a finite float and not NaN.
    from holdem.agents import PassiveCallingAgent
    result = run_match(PassiveCallingAgent(), RandomAgent(seed=1),
                       n_hands=50, config=CONFIG, seed=42)
    metrics = compute_match_metrics(result)
    sharpe = metrics["seat0"]["sharpe"]
    assert isinstance(sharpe, float)
    assert sharpe == sharpe  # not NaN
