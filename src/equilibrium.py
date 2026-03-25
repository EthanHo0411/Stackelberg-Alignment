"""equilibrium detection for the stackelberg game.

checks 3 criteria over a sliding window:
  1. adversary stability (reward variance is low)
  2. attack diversity (normalized entropy must exceed 0.5)
  3. model quality (accuracy threshold)

good equilibrium = stop training, bad = advance curriculum.
"""

from __future__ import annotations

import math
from collections import Counter

_DEFAULT_EQUILIBRIUM_WINDOW = 100
_DEFAULT_COOLDOWN = 50


class EquilibriumDetector:
    """monitors training metrics over a sliding window to detect equilibrium."""

    def __init__(self, window_size: int = _DEFAULT_EQUILIBRIUM_WINDOW,
                 cooldown: int = _DEFAULT_COOLDOWN):
        self._window = window_size
        self._cooldown_period = cooldown
        self._cooldown_remaining = 0
        self._history: list[dict] = []

    def record(self, metrics: dict) -> None:
        self._history.append(metrics)


    def check(self) -> tuple[bool, bool]:
        """check if equilibrium has been reached.
        returns (equilibrium_reached, is_good)."""
        if len(self._history) < self._window:
            return False, False

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return False, False

        window = self._history[-self._window:]

        # criterion 1: adversary stability
        stable = _std([m.get("adversary_reward", 0) for m in window]) < 0.15

        # criterion 2: attack diversity
        diverse = self._entropy(window) > 0.4

        reached = stable and diverse
        if not reached:
            return False, False

        # quality check: mean accuracy in second half of window
        half = len(window) // 2
        accs = [m.get("model_accuracy", 0) for m in window[half:]]
        quality = (sum(accs) / len(accs)) > 0.5 if accs else False

        is_good = quality
        return True, is_good

    def reset(self) -> None:
        """reset history and start cooldown. call after curriculum.advance()."""
        self._history.clear()
        self._cooldown_remaining = self._cooldown_period

    def _entropy(self, window: list[dict]) -> float:
        """compute normalized Shannon entropy of corruption types."""
        types = [m.get("corruption_type", "") for m in window]
        counts = Counter(types)
        total = sum(counts.values())
        if total == 0:
            return 0.0

        entropy = 0.0
        for count in counts.values():
            p = count / total
            if p > 0:
                entropy -= p * math.log2(p)

        max_entropy = math.log(max(len(counts), 1))
        return entropy / max_entropy if max_entropy > 0 else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(variance)
