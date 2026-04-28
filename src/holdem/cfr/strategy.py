"""
CFR strategy: storage, serialization, and lookup.

A CFRStrategy maps information-set keys to action probability distributions
over [FOLD, CHECK_CALL, BET_33, BET_75, RAISE_2_5X].

Action indices (must stay in sync with trainer.py and cfr_agent.py):
  0 = FOLD
  1 = CHECK_CALL  (check when no bet, call when facing a bet)
  2 = BET_33      (open bet 33% of pot)
  3 = BET_75      (open bet 75% of pot)
  4 = RAISE_2_5X  (raise 2.5x when facing a bet)
"""
from __future__ import annotations

import json
from pathlib import Path

N_ACTIONS = 5

# Sensible default when a key is unseen: lean toward check/call, some betting
_DEFAULT_PROBS = [0.05, 0.45, 0.15, 0.25, 0.10]


class CFRStrategy:
    """
    Trained CFR strategy table.

    Maps information-set keys (str) to action probabilities (list[float]
    of length N_ACTIONS). The average strategy (not the current strategy)
    is stored here; it converges to Nash equilibrium.
    """

    def __init__(
        self,
        strategy: dict[str, list[float]],
        iterations: int = 0,
    ) -> None:
        self._strategy = strategy
        self.iterations = iterations

    # -- lookup ------------------------------------------------------------

    def get_probs(self, key: str) -> list[float]:
        """Return action probabilities of length N_ACTIONS for an info set."""
        if key in self._strategy:
            return list(self._strategy[key])
        return list(_DEFAULT_PROBS)

    # -- persistence -------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_actions":  N_ACTIONS,
            "iterations": self.iterations,
            "n_infosets": len(self._strategy),
            "strategy":   self._strategy,
        }
        with open(path, "w") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> "CFRStrategy":
        with open(path) as f:
            payload = json.load(f)
        saved_n = payload.get("n_actions", 3)
        if saved_n != N_ACTIONS:
            raise ValueError(
                f"Saved model has {saved_n} actions but current code expects "
                f"{N_ACTIONS}. Retrain with: python scripts/train_cfr.py"
            )
        return cls(
            strategy=payload["strategy"],
            iterations=payload.get("iterations", 0),
        )

    # -- introspection -----------------------------------------------------

    @property
    def n_infosets(self) -> int:
        return len(self._strategy)

    def summary(self) -> str:
        return (
            f"CFRStrategy: {self.n_infosets:,} information sets"
            f"  |  {N_ACTIONS} actions"
            f"  |  trained for {self.iterations:,} iterations"
        )
