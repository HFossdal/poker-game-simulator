"""
Agents package.

Available agents:
  RandomAgent             - uniform random selection
  PassiveCallingAgent     - never bets; always calls/checks
  TightAggressiveAgent    - plays tight ranges, bets strongly when in
  LooseAggressiveAgent    - plays wide ranges, bets and raises frequently
  RuleBasedHeuristicAgent - multi-factor rule-based agent
  MonteCarloEquityAgent   - uses MC rollouts for equity-based decisions
  CFRAgent                - plays trained CFR approximate Nash strategy
  BayesianRangeAgent      - equity-based with Bayesian opponent range modelling
  KellyCriterionAgent     - Kelly-fraction bet sizing via MC equity
"""
from holdem.agents.base import Agent
from holdem.agents.action_abstraction import pick_abstract, filter_legal_abstract
from holdem.agents.random_agent import RandomAgent
from holdem.agents.passive_calling import PassiveCallingAgent
from holdem.agents.tight_aggressive import TightAggressiveAgent
from holdem.agents.loose_aggressive import LooseAggressiveAgent
from holdem.agents.rule_based import RuleBasedHeuristicAgent
from holdem.agents.monte_carlo_equity import MonteCarloEquityAgent, estimate_equity
from holdem.agents.cfr_agent import CFRAgent
from holdem.agents.bayesian_agent import BayesianRangeAgent
from holdem.agents.kelly_agent import KellyCriterionAgent

AGENT_REGISTRY: dict[str, type[Agent]] = {
    "random":       RandomAgent,
    "passive":      PassiveCallingAgent,
    "tag":          TightAggressiveAgent,
    "lag":          LooseAggressiveAgent,
    "rule_based":   RuleBasedHeuristicAgent,
    "monte_carlo":  MonteCarloEquityAgent,
    "cfr":          CFRAgent,
    "bayesian":     BayesianRangeAgent,
    "kelly":        KellyCriterionAgent,
}

__all__ = [
    "Agent",
    "pick_abstract", "filter_legal_abstract",
    "RandomAgent", "PassiveCallingAgent",
    "TightAggressiveAgent", "LooseAggressiveAgent",
    "RuleBasedHeuristicAgent", "MonteCarloEquityAgent",
    "CFRAgent", "BayesianRangeAgent", "KellyCriterionAgent",
    "estimate_equity",
    "AGENT_REGISTRY",
]
