"""Replay memory buffer for V4 continual adaptation.

Two strategies:
  reservoir      — unbiased random replacement (standard reservoir sampling)
  family_balanced — maintains per-family balance within the malicious budget
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ReplayBuffer:
    """Fixed-capacity replay buffer storing raw payloads + metadata.

    Embedding happens lazily at update time, so the buffer only holds strings.
    """

    def __init__(
        self,
        capacity: int = 2000,
        benign_frac: float = 0.50,
        strategy: str = "family_balanced",
    ) -> None:
        self.capacity = capacity
        self.benign_frac = benign_frac
        self.strategy = strategy
        self._items: list[dict[str, Any]] = []
        self._n_seen = 0   # total items offered (for reservoir denominator)

    # ── Public interface ──────────────────────────────────────────────────────

    def add_batch(self, df: pd.DataFrame, window_id: str) -> None:
        """Add labeled rows from a window DataFrame."""
        for _, row in df.iterrows():
            item = {
                "query":  str(row["query"]),
                "label":  int(row["label"]),
                "family": str(row.get("attack_family", "Unknown")),
                "window": window_id,
                "source": str(row.get("source", "unknown")),
            }
            self._insert(item)

        if self.strategy == "family_balanced":
            self._rebalance()

    def sample(self, n: int) -> list[dict[str, Any]]:
        """Sample up to n items uniformly (without replacement)."""
        if not self._items:
            return []
        n = min(n, len(self._items))
        idx = np.random.choice(len(self._items), size=n, replace=False)
        return [self._items[i] for i in idx]

    def to_dataframe(self) -> pd.DataFrame:
        if self._items:
            return pd.DataFrame(self._items)
        return pd.DataFrame(columns=["query", "label", "family", "window", "source"])

    def __len__(self) -> int:
        return len(self._items)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _insert(self, item: dict) -> None:
        self._n_seen += 1
        if len(self._items) < self.capacity:
            self._items.append(item)
        elif self.strategy == "reservoir":
            j = int(np.random.randint(0, self._n_seen))
            if j < self.capacity:
                self._items[j] = item
        # family_balanced: over-capacity items are handled by _rebalance

    def _rebalance(self) -> None:
        """Enforce benign/malicious split and per-family balance."""
        if len(self._items) <= self.capacity:
            return

        df = pd.DataFrame(self._items)
        n_ben_target = int(self.capacity * self.benign_frac)
        n_mal_target = self.capacity - n_ben_target

        benign = df[df["label"] == 0]
        malicious = df[df["label"] == 1]

        # Sample benign
        n_ben = min(len(benign), n_ben_target)
        ben_part = benign.sample(n=n_ben, random_state=42) if n_ben > 0 else pd.DataFrame()

        # Sample malicious per-family equally
        mal_parts = []
        if len(malicious) > 0:
            families = malicious["family"].unique()
            per_fam = max(1, n_mal_target // len(families))
            for fam in families:
                fam_rows = malicious[malicious["family"] == fam]
                n_fam = min(len(fam_rows), per_fam)
                if n_fam > 0:
                    mal_parts.append(fam_rows.sample(n=n_fam, random_state=42))

        mal_part = pd.concat(mal_parts, ignore_index=True) if mal_parts else pd.DataFrame()
        combined = pd.concat([ben_part, mal_part], ignore_index=True)
        self._items = combined.to_dict("records")
        logger.debug(
            "Buffer rebalanced: %d items  benign=%d  malicious=%d",
            len(self._items),
            int((combined["label"] == 0).sum()),
            int((combined["label"] == 1).sum()),
        )
