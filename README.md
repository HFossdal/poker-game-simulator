# HoldemLab

**Heads-Up Texas Hold'em Research Sandbox**

A compact, correct implementation of heads-up no-limit Texas Hold'em for
simulation, human play, and strategy evaluation. The code is meant to be
readable and demonstrable — not a production platform, and not a GTO solver.

---

## What this is

HoldemLab is a self-contained poker engine and evaluation framework that supports:

- Correct heads-up Hold'em game simulation
- Terminal human-vs-agent play
- Agent-vs-agent matches and round-robin tournaments
- Monte Carlo equity estimation
- Results saved to CSV for analysis
- Plots of chip curves and matchup matrices

The project is designed around disciplined evaluation: repeated matches,
explicit seeding, and honest reporting of what the agents actually are
(simple heuristics and one equity-based agent — not solvers).

---

## Why heads-up Hold'em

Heads-up Hold'em is a tractable but strategically non-trivial game. Two players,
one deck, hidden information, adversarial betting. It requires:

- Reasoning under uncertainty (you do not know the opponent's cards)
- Expected value thinking (pot odds, implied odds)
- Adversarial dynamics (your opponent reacts to your actions)
- Positional awareness (who acts first changes every street)

These properties make heads-up Hold'em a useful test bed for studying
decision-making under uncertainty — relevant to quantitative, strategic,
and adversarial reasoning problems.

---

## Action abstraction

The engine supports true no-limit bet sizing. For agent decision-making
and human play, a fixed abstract action set is used:

| Abstract action | Concrete meaning |
|---|---|
| fold | Surrender the hand |
| check | Pass (no bet outstanding) |
| call | Match the current bet |
| bet_33 | Bet 33% of the pot |
| bet_75 | Bet 75% of the pot |
| bet_125 | Bet 125% of the pot |
| raise_2_5x | Raise to 2.5× the current bet |
| raise_4x | Raise to 4× the current bet |
| all_in | Go all-in |

Sizes are rounded to integer chips and clamped to [min_bet, stack].
If a clamped size equals the stack, it becomes all-in.
Fallback rules are documented in `src/holdem/agents/action_abstraction.py`.

---

## What is implemented

- Standard 52-card deck with seeded shuffle
- Heads-up blind and positional rules (documented explicitly)
- Full street progression: preflop → flop → turn → river → showdown
- Legal action generation (no-limit: fold, check, call, bet, raise, all-in)
- Action validation (illegal actions raise ValueError)
- Hand evaluator: 7-card best-hand from C(7,5) combinations
- All-in handling with excess chip return (no side pots needed for heads-up)
- Split pot support (odd chip goes to seat 0 by convention)
- Hand history logging (JSON)
- Agents: Random, Passive, TAG, LAG, RuleBased, MonteCarlo, CFR, Bayesian, Kelly
- Match runner: fixed-stack repeated hands, alternating dealer
- Round-robin tournament with leaderboard
- Per-hand metrics: chips/hand, bb/100, bb/100 std, Sharpe analog, VPIP, PFR, showdown rate
- **Statistical rigor**: bootstrap 95% CI, Mann-Whitney U tests, sample size estimation
- **CFR solver**: vanilla Counterfactual Regret Minimization on an abstracted game tree
- **Kelly bankroll analysis**: simulate bankroll trajectories under Kelly, half-Kelly, and fixed staking
- Analysis: chips curves, matchup matrix heatmap
- Tests for core engine rules

---

## Agents

| Agent | Key | Description |
|---|---|---|
| RandomAgent | `random` | Picks uniformly from legal actions |
| PassiveCallingAgent | `passive` | Checks or calls; never bets or raises |
| TightAggressiveAgent | `tag` | Tight range; bets and raises strongly when in |
| LooseAggressiveAgent | `lag` | Wide range; bets and raises frequently |
| RuleBasedHeuristicAgent | `rule_based` | Multi-factor rule-based; position-aware |
| MonteCarloEquityAgent | `monte_carlo` | MC rollouts to estimate equity; pot-odds decisions |
| CFRAgent | `cfr` | Plays trained CFR approximate Nash equilibrium strategy |
| BayesianRangeAgent | `bayesian` | Bayesian posterior over opponent range; equity-aware |
| KellyCriterionAgent | `kelly` | Kelly-fraction bet sizing via MC equity estimate |

The CFRAgent is trained offline via `scripts/train_cfr.py` (see below). All
other agents are heuristic and do not approach game-theoretically optimal play.

---

## Installation

```bash
# Clone and install
pip install -e ".[dev]"

# Or install requirements directly
pip install -r requirements.txt
```

Requires Python 3.11+.

---

## Play against an agent

```bash
python scripts/play_cli.py
```

Options:
```
--agent   random|passive|tag|lag|rule_based|monte_carlo|cfr|bayesian|kelly
--hands   N   (number of hands, default 20)
--seed    N   (random seed for reproducibility)
--stack   N   (starting stack, default 200 chips)
```

Example:
```bash
python scripts/play_cli.py --agent monte_carlo --hands 30
```

You will see your hole cards, the board, the pot, and legal actions
numbered 1–N. Enter the action number to act.

---

## Run an agent-vs-agent match

```bash
python scripts/run_match.py --agent0 tag --agent1 monte_carlo --hands 1000 --seed 42
```

Results are printed as a match report and saved to `outputs/matches/`.

---

## Run a tournament

```bash
python scripts/run_tournament.py --hands 500 --seed 42
```

Runs all agents in round-robin and prints a leaderboard. Results saved to
`outputs/tournaments/`.

---

## Train a CFR strategy

```bash
python scripts/train_cfr.py --iterations 50000 --seed 42
```

This trains a Counterfactual Regret Minimization (CFR) strategy and evaluates
it against baselines with bootstrap confidence intervals. The trained strategy
is saved to `models/cfr_strategy.json` and can be loaded for later use.

No pre-trained model is committed. Run `train_cfr.py` to generate one.
Note the abstraction limitation documented in the limitations section — more
iterations improve convergence within the abstraction but do not fix the
transfer error to the full game.

Options:
```
--iterations  N     CFR iterations (default: 50,000; more = better convergence)
--seed        N     RNG seed
--eval-hands  N     Hands per evaluation matchup (default: 2,000)
--load        PATH  Skip training, load existing strategy
```

CFR is the algorithm behind Libratus, the first AI to beat professional poker
players at heads-up no-limit Hold'em. This implementation uses an abstracted
game tree (8 preflop buckets, 5 postflop equity buckets, 3 actions per decision)
for tractability. The abstraction trades some precision for speed.

---

## Kelly bankroll analysis

```bash
python scripts/kelly_bankroll_analysis.py --hands 1 --sessions 500
```

Calibrates an agent's edge and variance against an opponent, then simulates
bankroll trajectories under three staking strategies: full Kelly, half-Kelly,
and fixed fraction. Prints a summary table (median final bankroll, growth
multiple, P(ruin), P(double)) and saves a plot to `outputs/plots/`.

Use `--hands 1` for correct Kelly semantics: each session is a single hand,
so maximum loss equals the buy-in. With multiple hands per session, cumulative
losses can exceed the buy-in, violating the Kelly model's assumptions.

The Kelly fraction is computed as `f* = μ × stack / σ²` (normalised by stack
size to account for proportional blind scaling). The fixed fraction defaults
to `f*/4` so the comparison shows Kelly clearly outperforming under-betting.
In practice, Half-Kelly often beats Full Kelly in median growth because poker
P&L has heavier tails than the Gaussian approximation assumes.

Options:
```
--agent          Agent to evaluate (default: kelly)
--opponent       Opponent agent (default: random)
--sessions       N   Sessions per path (default: 200)
--hands          N   Hands per session (default: 200; use 1 for correct Kelly model)
--paths          N   Independent bankroll paths (default: 100)
--bankroll       N   Starting bankroll in chips (default: 10000)
--fixed-fraction F   Fixed buy-in fraction (default: f*/4)
--seed           N   RNG seed
--no-plot            Skip plot output
```

![Kelly bankroll analysis](assets/kelly_bankroll_analysis.png)

---

## Demo one hand

```bash
python scripts/demo_hand_history.py --seed 42
```

Prints a full hand trace with every action, the final board, and hand
evaluations. Hand history saved to `outputs/hand_histories/`.

---

## Run tests

```bash
pytest tests/ -v
# or
make test
```

---

## Outputs

| Directory | Contents |
|---|---|
| `outputs/hand_histories/` | JSON per-hand logs |
| `outputs/matches/` | CSV per-hand match results |
| `outputs/tournaments/` | CSV per-hand tournament results |
| `outputs/plots/` | PNG chip curves and matchup matrices |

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

## Limitations and honest caveats

- No side pots (not needed for heads-up; documented as assumption)
- Most agents assume a uniformly random opponent hand (no range narrowing); BayesianRangeAgent is the exception
- Monte Carlo equity (RandomAgent through MonteCarloEquityAgent) assumes a uniformly random opponent hand
- bb/100 results over 1,000 hands have wide confidence intervals (~±50 bb/100)
- **CFR abstraction pathology**: the CFR agent is trained to 500,000 iterations
  and converges within its abstracted game tree (4,698 information sets, 5
  postflop equity buckets). However, the coarse abstraction causes significant
  transfer error — the abstracted Nash equilibrium does not produce a strong
  strategy in the full game. In benchmarks, CFR beats random (+299 bb/100) but
  loses to both the rule-based heuristic (-156 bb/100) and the Monte Carlo
  equity agent (-838 bb/100). The rule-based loss occurs because CFR cannot
  distinguish tight vs. loose opponent ranges within its buckets; the MC loss
  occurs because CFR bluffs into a calling station that sizes calls by equity.
  This is a documented failure mode of coarse-abstraction CFR (abstraction
  pathologies) and would require finer bucketing or MCCFR to resolve.

---

## Relevance to quantitative and strategic reasoning

The core skills this project demonstrates:

- **Probabilistic reasoning** — equity estimation, pot odds, expected value
- **Adversarial simulation** — agents with different strategies competing
- **Reproducible evaluation** — seeded runs, CSV outputs, controlled metrics
- **Clean software engineering** — typed, modular, tested Python
- **Honest methodology** — limitations documented, no overclaiming

These transfer directly to problems in quantitative analysis, simulation,
game theory, and decision-making under uncertainty.

---

## Future work

The following extensions would meaningfully improve the project. They are
scoped, prioritised, and documented here rather than partially implemented.

### Deeper opponent modelling
`BayesianRangeAgent` updates a posterior over the opponent's hole cards based
on observed actions. The current prior is uniform and the likelihood model is
a simple hand-strength heuristic. Richer likelihoods (bet-size-dependent,
position-adjusted, street-by-street) would narrow the range estimate more
accurately and improve decision quality beyond the current implementation.

### Finer CFR abstraction (highest priority for CFR quality)
The current CFR uses 8 preflop buckets and 5 postflop equity buckets, which
produces abstraction pathologies — the trained strategy loses to structured
heuristic opponents because it cannot distinguish situations that differ only
at the sub-bucket level. Benchmarks confirm this: CFR beats random but loses
to the rule-based and Monte Carlo agents. Increasing to 20+ buckets with
richer features (suit texture, board wetness, paired board detection) would
reduce transfer error. MCCFR variants (chance sampling, external sampling)
would allow finer abstraction without proportionally increasing training time.

### Exploitability measurement
Compute an approximate best-response strategy against the CFR agent, then
measure the exploitability (distance from Nash equilibrium). This requires
a separate solver pass and is the standard correctness metric for CFR solvers.

### EV tracking and P&L attribution
Log the expected value of each decision (using the MC equity estimate) and
compare to realised outcomes per hand. Break down EV by street, position,
and hand category. Equivalent to P&L attribution in trading — "where did
the edge come from?"

### Position and hand breakdown analysis
Compute separate bb/100 estimates conditioned on position (in position vs.
out of position), hole card bucket, and street reached. Enables identification
of which situations each agent handles well or poorly.

### Variance reduction in Monte Carlo equity
The current MC equity estimator uses uniform random sampling. Importance
sampling or stratified sampling over opponent hand categories could reduce
variance by 2–5× for the same number of rollouts, improving decision quality
in the MonteCarloEquityAgent.

### Multi-agent iterated training
Train successive generations of agents against each other (self-play loop).
Measure whether each generation exploits the previous one, and whether the
sequence converges or cycles. This is the structure of arms-race dynamics
in adversarial ML and some trading environments.
