# HoldemLab

Heads-up no-limit Texas Hold'em engine, written in Python. Supports human-vs-agent play, agent-vs-agent matches, round-robin tournaments, and bankroll simulation.

---

## What's in here

- Correct heads-up Hold'em game engine (blind rules, street progression, all-in handling, split pots)
- 9 agents ranging from random to Monte Carlo equity to CFR
- CLI to play against any agent in the terminal
- Match runner with seeded reproducibility and CSV output
- Round-robin tournament with leaderboard
- Per-hand metrics: bb/100, Sharpe analog, VPIP, PFR, showdown rate
- Bootstrap 95% CI and Mann-Whitney U significance tests
- Vanilla CFR solver on an abstracted game tree
- Kelly bankroll simulation (full Kelly, half-Kelly, fixed fraction)
- 91 tests

---

## Agents

| Agent | Key | Description |
|---|---|---|
| RandomAgent | `random` | Uniform random over legal actions |
| PassiveCallingAgent | `passive` | Checks or calls, never bets |
| TightAggressiveAgent | `tag` | Tight range, bets strongly when in |
| LooseAggressiveAgent | `lag` | Wide range, frequent aggression |
| RuleBasedHeuristicAgent | `rule_based` | Position-aware multi-factor heuristic |
| MonteCarloEquityAgent | `monte_carlo` | MC rollouts for equity, pot-odds decisions |
| CFRAgent | `cfr` | Trained CFR strategy (see limitations) |
| BayesianRangeAgent | `bayesian` | Bayesian posterior over opponent range |
| KellyCriterionAgent | `kelly` | Kelly-fraction bet sizing via MC equity |

---

## Action abstraction

The engine takes true no-limit bet sizes. Agents work over a fixed abstract set:

| Action | Meaning |
|---|---|
| fold | Surrender |
| check | Pass (no bet outstanding) |
| call | Match current bet |
| bet_33 | Bet 33% of pot |
| bet_75 | Bet 75% of pot |
| bet_125 | Bet 125% of pot |
| raise_2_5x | Raise to 2.5x current bet |
| raise_4x | Raise to 4x current bet |
| all_in | All-in |

Sizes round to integer chips, clamped to [min_bet, stack]. If the clamped size hits the stack it becomes all-in. Fallback rules are in `src/holdem/agents/action_abstraction.py`.

---

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python 3.11+.

---

## Play against an agent

```bash
python scripts/play_cli.py --agent monte_carlo --hands 30
```

Options:
```
--agent   random|passive|tag|lag|rule_based|monte_carlo|cfr|bayesian|kelly
--hands   N   (default 20)
--seed    N
--stack   N   (default 200 chips)
```

Your hole cards, board, pot, and numbered action list are printed each turn.

---

## Agent vs agent match

```bash
python scripts/run_match.py --agent0 tag --agent1 monte_carlo --hands 1000 --seed 42
```

Prints a match report and saves per-hand CSV to `outputs/matches/`.

---

## Tournament

```bash
python scripts/run_tournament.py --hands 500 --seed 42
```

Round-robin across all agents. Leaderboard printed and saved to `outputs/tournaments/`.

---

## Train a CFR strategy

```bash
python scripts/train_cfr.py --iterations 50000 --seed 42
```

Trains a vanilla CFR strategy and saves it to `models/cfr_strategy.json`. No pre-trained model is committed — see the limitations section before spending time on this.

Options:
```
--iterations  N     (default 50,000)
--seed        N
--eval-hands  N     (default 2,000)
--load        PATH  Load existing strategy instead of training
```

---

## Kelly bankroll analysis

```bash
python scripts/kelly_bankroll_analysis.py --hands 1 --sessions 500
```

Calibrates edge and variance against an opponent, then simulates bankroll trajectories under full Kelly, half-Kelly, and a fixed fraction. Prints median final bankroll, growth multiple, P(ruin), P(double), and saves a plot.

Use `--hands 1` so each session is one hand and the maximum loss equals the buy-in. With multiple hands per session, cumulative losses can exceed the buy-in, which breaks the Kelly single-wager assumption.

The Kelly fraction is `f* = mu * stack / sigma^2`. The stack normalisation accounts for proportional blind scaling. Fixed fraction defaults to `f*/4`. In the simulation, half-Kelly tends to beat full Kelly in median growth because poker P&L has heavier tails than the Gaussian approximation, so the true optimal fraction sits slightly below the formula's output.

Options:
```
--agent          (default: kelly)
--opponent       (default: random)
--sessions       N   (default: 200)
--hands          N   (default: 1)
--paths          N   (default: 100)
--bankroll       N   (default: 10000)
--fixed-fraction F   (default: f*/4)
--seed           N
--no-plot
```

![Kelly bankroll analysis](assets/kelly_bankroll_analysis.png)

---

## Demo one hand

```bash
python scripts/demo_hand_history.py --seed 42
```

Prints a full hand trace with actions, board, and hand evaluations. Saves JSON to `outputs/hand_histories/`.

---

## Tests

```bash
pytest tests/ -v
```

---

## Outputs

| Directory | Contents |
|---|---|
| `outputs/hand_histories/` | JSON hand logs |
| `outputs/matches/` | CSV match results |
| `outputs/tournaments/` | CSV tournament results |
| `outputs/plots/` | PNG plots |

---

## Project structure

```
src/holdem/
  engine/       cards, deck, hand_eval, actions, state, rules,
                transition, settlement, observation, history
  agents/       base, action_abstraction, random, passive,
                tight_aggressive, loose_aggressive, rule_based,
                monte_carlo, cfr_agent, bayesian_agent, kelly_agent
  cli/          render, prompts, session
  eval/         match, tournament, metrics, reporting
  analysis/     summaries, plots
  utils/        rng, io, formatting
scripts/        play_cli, run_match, run_tournament, train_cfr,
                kelly_bankroll_analysis, analyze_results, demo
tests/          test_cards, test_deck, test_blinds_and_positions,
                test_legal_actions, test_betting_rounds, test_showdown,
                test_split_pot, test_determinism, test_hand_history
docs/           project_overview, engine_design, agent_design,
                evaluation, future_work
```

---

## Limitations

- No side pots. Heads-up only, so this isn't needed.
- Most agents assume the opponent holds a uniformly random hand. BayesianRangeAgent is the exception.
- bb/100 estimates over 1,000 hands have wide confidence intervals (~±50 bb/100).
- **CFR**: trained to 500,000 iterations over 4,698 information sets with 5 postflop equity buckets. The strategy converges within the abstraction but transfers poorly to the full game. Benchmarks: CFR beats random (+299 bb/100), loses to rule-based (-156 bb/100), loses badly to Monte Carlo (-838 bb/100). The coarse postflop buckets prevent the strategy from distinguishing opponent tendencies, and the fixed bluffing frequencies get exploited by equity-aware calling. Finer bucketing or MCCFR would reduce this, but 500k iterations at the current abstraction is a ceiling, not a floor.

---

## Why heads-up Hold'em

Two players, one deck, hidden information. Each decision requires an equity estimate, a pot-odds check, and a read on position. The game is small enough to build correctly from scratch and large enough to reward better decision-making. The agents in this repo demonstrate a range of approaches from pure random to CFR-approximate Nash equilibrium, and the evaluation framework produces statistically grounded comparisons between them.

---

## Future work

### Better opponent modelling
BayesianRangeAgent maintains a posterior over the opponent's hole cards and updates on observed actions. The likelihood model is a hand-strength heuristic. Bet-size-dependent, position-adjusted, street-by-street likelihoods would give tighter range estimates and better decisions.

### Finer CFR abstraction
The current 5-bucket postflop abstraction causes the CFR strategy to treat meaningfully different board textures as identical. Increasing to 20+ buckets with features like suit texture, paired board detection, and board wetness would reduce transfer error. MCCFR (chance or external sampling) would let the abstraction get finer without proportionally increasing training time.

### Exploitability measurement
A best-response pass against the CFR agent would give an exploitability number — the standard correctness metric for CFR implementations.

### EV tracking
Log the expected value of each decision alongside the realised outcome. Broken down by street, position, and hand category, this gives a P&L attribution showing where each agent's edge actually comes from.

### Position and hand category breakdowns
Separate bb/100 estimates by position (in position vs out of position), hole card bucket, and street reached. Useful for identifying which spots each agent handles well or poorly.

### Variance reduction in MC equity
The current estimator samples opponent hands uniformly. Importance sampling or stratified sampling over hand categories would reduce variance without increasing rollout count.
