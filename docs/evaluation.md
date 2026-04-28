# Evaluation

## Overview

Agent performance is measured through repeated fixed-stack matches and
round-robin tournaments. Each hand is independent (stacks reset to the
starting stack per hand), which makes results comparable across matchups.

## Match structure

A match runs N hands between two agents. The dealer alternates each hand
to control for positional advantage. Typical match sizes: 500–2000 hands.

## Metrics

### Primary metrics
- **chips/hand** — Average chips won per hand (positive = winning)
- **bb/100** — Chips won per 100 hands in big blind units. This is the
  standard poker metric for win rate. 10 bb/100 is a meaningful edge.

### Secondary metrics
- **VPIP** — fraction of preflop hands where the agent voluntarily put
  chips in. Higher VPIP = looser range.
- **PFR** — fraction of preflop hands where the agent raised.
- **Showdown rate** — fraction of hands that reached showdown.
- **Win without showdown** — won by opponent folding.

### Limitations
- These baseline agents are not strong. Results reflect relative
  performance among simple heuristics, not proximity to GTO play.
- 1000 hands gives rough estimates; poker variance is high.
- No confidence intervals are computed automatically.

## Tournament

A round-robin tournament runs every pairwise matchup. The leaderboard
is sorted by total chips won across all matchups.

The matchup matrix shows net chips for each ordered pair (row vs column).
A positive entry means the row agent won chips from the column agent.

## Reproducibility

All matches support explicit seeds. The same seed with the same agents
produces identical outcomes. Use seeded runs for regression testing.

## What evaluation does not tell you

- Results say nothing about performance against real or competent opponents.
- A high bb/100 against RandomAgent does not mean the agent is strong.
- Rankings among these simple baselines are illustrative only.
