# Agent Design

## Philosophy
Baseline agents should be simple, readable, and easy to compare.

## Agent types
Initial agents include:
- random
- passive calling
- tight-aggressive
- loose-aggressive
- rule-based heuristic
- Monte Carlo equity-based

## Decision inputs
Agents should act from a compact observation containing:
- private cards
- board cards
- street
- pot size
- stack sizes
- amount to call
- legal actions
- betting history summary if useful

## Future expansion
The project should remain open to stronger agents later, such as:
- opponent-modelling agents
- regret-minimization agents
- policy-table agents