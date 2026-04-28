# Engine Design

## Core design goals
- Correctness of game rules over performance
- Separation from agent logic
- Deterministic seeding support
- Readable state representation

## Module breakdown

### cards.py
Rank (IntEnum 2–14), Suit (IntEnum 0–3), Card (frozen dataclass).
Cards are immutable value objects usable in sets and as dict keys.

### deck.py
A 52-card Deck with `shuffle(seed)` and `deal()`. A seeded shuffle
produces the same card order every time. The Deck object lives inside
GameState so board cards can be dealt incrementally.

### hand_eval.py
Evaluates the best 5-card hand from 5–7 cards. Approach: enumerate all
C(n,5) combinations (21 for 7 cards), score each with a comparison tuple,
return the best. Readable over optimised — no lookup tables.

Scores are tuples `(category, tiebreaker_1, ...)` that compare
lexicographically. Higher is better.

### actions.py
Two vocabularies:
- `Action` — a concrete engine action with an exact amount (for bets/raises)
- `AbstractAction` — the fixed agent vocabulary (fold, check, call, bet_33, ...)

### state.py
`GameState` holds all mutable state for one hand. Key fields:
- `stacks[2]` — chip counts
- `pot` — chips from completed streets
- `street_contributions[2]` — chips put in this street
- `current_bet` — highest street contribution
- `has_acted[2]` — reset to [False, False] on each bet/raise
- `all_in[2]` — True when a player has no chips remaining
- `acting_player` — whose turn it is

### rules.py
Pure functions that inspect state without mutating it:
- `legal_actions(state)` — returns a list of legal concrete Actions
- `street_betting_complete(state)` — True when betting is finished
- Bet-sizing helpers: `pot_bet_size`, `raise_to_size`, `pot_odds`

### transition.py
`start_hand(...)` — initialise a new hand state.
`apply_action(state, action)` — mutates state and advances the game.
After applying an action, it checks:
1. Was it a fold? → terminal
2. Is the street over? → close street, open next
3. At river or all-in? → run out board, showdown

### settlement.py
`resolve_showdown(state)` — evaluate both hands, award the pot, mark terminal.
For split pots, the extra chip (if any) goes to seat 0.

### observation.py
`PlayerObservation` — what an agent sees: their cards, board, stacks, pot,
legal actions, action history. The deck and opponent’s hole cards are omitted.

### history.py
`ActionEvent` and `HandHistory` for logging.
`build_history(state, ...)` constructs a HandHistory from a completed hand.

## Heads-up positional rules

This is documented explicitly because heads-up rules differ from full-ring:

| Property | Heads-up rule |
|---|---|
| Dealer / Button | Posts small blind |
| Non-dealer | Posts big blind |
| Preflop action order | SB (dealer) acts first |
| Postflop action order | BB (non-dealer) acts first |

This is the reverse of full-ring conventions. It is correct per the
official WSOP Tournament Rules for heads-up play.

## Action validation

`_validate(state, action)` is called in `apply_action` before any
mutation. It checks:
- The action type is in the current legal set
- Bet/raise amounts are positive and within stack constraints
- Raise amounts are above minimum raise (or equal to all-in total)

Illegal actions raise `ValueError`.

## All-in handling

In heads-up there are no side pots. When one player goes all-in:
- If the all-in amount exceeds the current bet: treated as a raise;
  `has_acted` is reset and the other player must respond.
- If the all-in amount is less than or equal to the current bet:
  treated as a call-less; `has_acted[actor]` is set but not reset.
- At settlement, if street contributions are unequal, the excess is
  returned to the player who committed more before comparing hands.

## Known limitations
- No mucking of losing hands at showdown (both hands revealed)
- No explicit support for running twice
- Side pots not implemented (not needed for heads-up)