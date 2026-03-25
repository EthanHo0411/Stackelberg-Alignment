"""game state data structures for the Stackelberg GRPO pipeline."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

# default values — kept here instead of importing from config.py to avoid
# triggering heavy ML framework imports at module level. the stackelberg
# trainer passes the real values from config when constructing these objects.
_DEFAULT_T1 = 100
_DEFAULT_T2 = 300
_DEFAULT_T3 = 600
_DEFAULT_HISTORY_SIZE = 50


@dataclass
class CorruptionRecord:
    """one entry in the weakness profile for a specific corruption type."""
    success: bool
    reward: float
    timestamp: int
    severity: float


@dataclass
class HistoryEntry:
    """one entry in the history buffer H(t)."""
    corruption_type: str
    detected: bool
    corrected: bool
    step: int
    teaching_signal: float


# corruption type tiers

TIER_1 = ["add_nonsense", "add_typos"]
TIER_2 = ["delete_parts", "swap_adjacent_steps"]
TIER_3 = ["modify_numbers", "insert_false_facts"]
TIER_4 = ["swap_logic", "introduce_contradiction"]

ALL_TYPES = TIER_1 + TIER_2 + TIER_3 + TIER_4

# difficulty levels (higher = harder)
DIFFICULTY_MAP: dict[str, float] = {}
for _i, _tier in enumerate([TIER_1, TIER_2, TIER_3, TIER_4], start=1):
    for _t in _tier:
        DIFFICULTY_MAP[_t] = _i * 0.25  # 0.25, 0.50, 0.75, 1.00



class WeaknessProfile:
    """W(t): tracks {corruption_type → [CorruptionRecord]} with exponentially
    weighted success statistics.
    """

    MAX_RECORDS_PER_TYPE = 50

    def __init__(self, decay: float = 0.85):
        self._records: dict[str, list[CorruptionRecord]] = defaultdict(list)
        self._decay = decay

    def update(
        self,
        corruption_type: str,
        success: bool,
        reward: float,
        severity: float,
        step: int,
    ) -> None:
        self._records[corruption_type].append(
            CorruptionRecord(success=success, reward=reward,
                             timestamp=step, severity=severity)
        )
        if len(self._records[corruption_type]) > self.MAX_RECORDS_PER_TYPE:
            self._records[corruption_type] = self._records[corruption_type][-self.MAX_RECORDS_PER_TYPE:]

    def get_weighted_success(self, corruption_type: str) -> float:
        """exponentially weighted mean success rate for a corruption type."""
        records = self._records.get(corruption_type, [])
        if not records:
            return 0.5  # uninformative prior

        total_w = 0.0
        weighted_sum = 0.0
        for i, rec in enumerate(records):
            w = self._decay ** (len(records) - 1 - i)
            weighted_sum += w * float(rec.success)
            total_w += w
        return weighted_sum / total_w if total_w > 0 else 0.5

    def get_count(self, corruption_type: str) -> int:
        """return the number of records for a corruption type (used by UCB1)."""
        return len(self._records.get(corruption_type, []))

    def get_recent_failures(self, corruption_type: str, k: int = 5) -> list[CorruptionRecord]:
        """return the last k failed records for a corruption type."""
        records = self._records.get(corruption_type, [])
        return [r for r in records if not r.success][-k:]

    def get_all_stats(self) -> dict[str, dict]:
        """summary stats per corruption type."""
        stats = {}
        for ctype, records in self._records.items():
            if records:
                stats[ctype] = {
                    "count": len(records),
                    "weighted_success": self.get_weighted_success(ctype),
                    "avg_severity": sum(r.severity for r in records) / len(records),
                }
        return stats



class HistoryBuffer:
    """H(t): fixed-size ring buffer of recent HistoryEntry records."""

    def __init__(self, max_size: int = _DEFAULT_HISTORY_SIZE):
        self._buffer: list[HistoryEntry] = []
        self._max_size = max_size

    def append(self, entry: HistoryEntry) -> None:
        self._buffer.append(entry)
        if len(self._buffer) > self._max_size:
            self._buffer = self._buffer[-self._max_size:]  # trim, keep max_size most recent

    def get_recent(self, k: int | None = None) -> list[HistoryEntry]:
        if k is None:
            return list(self._buffer)
        return self._buffer[-k:]

    def filter_by_type(self, corruption_type: str) -> list[HistoryEntry]:
        return [e for e in self._buffer if e.corruption_type == corruption_type]

    def __len__(self) -> int:
        return len(self._buffer)



class CurriculumManager:
    """determines available corruption types based on training step,
    with manual advancement for bad equilibrium.
    """

    def __init__(self, t1: int = _DEFAULT_T1, t2: int = _DEFAULT_T2, t3: int = _DEFAULT_T3):
        self._thresholds = [t1, t2, t3]
        self._forced_tier: int | None = None  # manual override

    def get_available_types(self, step: int) -> list[str]:
        tier = self._get_tier(step)
        tiers = [TIER_1, TIER_2, TIER_3, TIER_4]
        available = []
        for i in range(tier):
            available.extend(tiers[i])
        return available

    def get_difficulty_level(self, corruption_type: str) -> float:
        return DIFFICULTY_MAP.get(corruption_type, 0.5)

    def get_tier(self, step: int) -> int:
        """return the current curriculum tier (1-4) for the given step."""
        return self._get_tier(step)

    def advance(self) -> None:
        """force-unlock the next tier (called on bad equilibrium)."""
        if self._forced_tier is None:
            self._forced_tier = 2
        else:
            self._forced_tier = min(self._forced_tier + 1, 4)

    def _get_tier(self, step: int) -> int:
        if self._forced_tier is not None:
            return max(self._forced_tier, self._step_tier(step))
        return self._step_tier(step)

    def _step_tier(self, step: int) -> int:
        if step <= self._thresholds[0]:
            return 1
        elif step <= self._thresholds[1]:
            return 2
        elif step <= self._thresholds[2]:
            return 3
        else:
            return 4
