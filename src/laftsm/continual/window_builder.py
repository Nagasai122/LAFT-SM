"""Build ordered stream windows for V4 continual adaptation.

The canonical 8-window stream:
  W1-W2: known families + benign (stable baseline)
  W3:    benign template drift begins
  W4:    new family introduced (sparse labels)
  W5:    more new family + drift continues
  W6:    Obfuscated proportion increases
  W7:    CSIC-like HTTP domain shift
  W8:    mixed advanced regime (retention check)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from laftsm.continual.config_continual import (
    NEW_FAMILY,
    WINDOW_ATTACK,
    WINDOW_BENIGN,
)
from laftsm.config import CSIC_CSV, SEED, SQLI_CSV
from laftsm.data.loader import load_csic_sqli_subset, load_sqli_dataset

logger = logging.getLogger(__name__)


@dataclass
class StreamWindow:
    window_id: str          # "W1" … "W8"
    name: str
    df: pd.DataFrame        # columns: query, label, attack_family, source
    n_labeled_malicious: int
    n_labeled_benign: int

    @property
    def malicious_df(self) -> pd.DataFrame:
        return self.df[self.df["label"] == 1].copy()

    @property
    def benign_df(self) -> pd.DataFrame:
        return self.df[self.df["label"] == 0].copy()

    @property
    def n_total(self) -> int:
        return len(self.df)


def _sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if len(df) == 0:
        return df.copy()
    if len(df) <= n:
        return df.copy()
    return df.iloc[rng.choice(len(df), size=n, replace=False)].copy()


def build_default_stream(
    seed: int = SEED,
    new_family: str = NEW_FAMILY,
    n_benign: int = WINDOW_BENIGN,
    n_attack: int = WINDOW_ATTACK,
) -> list[StreamWindow]:
    """Return the canonical 8-window V4 stream."""
    rng = np.random.default_rng(seed)

    logger.info("Loading dataset for V4 stream …")
    split = load_sqli_dataset(str(SQLI_CSV), seed=seed)
    test_df = split.test.copy()

    benign = test_df[test_df["label"] == 0].copy()
    new_fam_df = test_df[test_df["attack_family"] == new_family].copy()
    known_fam_df = test_df[
        (test_df["label"] == 1) & (test_df["attack_family"] != new_family)
    ].copy()
    obf_df = test_df[test_df["attack_family"] == "Obfuscated"].copy()

    # Try CSIC for W7 domain shift
    csic_benign = pd.DataFrame()
    if CSIC_CSV.exists():
        try:
            csic_all = load_csic_sqli_subset(str(CSIC_CSV))
            csic_benign = csic_all[csic_all["label"] == 0].copy()
        except Exception:
            pass

    logger.info(
        "Stream data — benign:%d  known_attack:%d  %s:%d  csic_benign:%d",
        len(benign), len(known_fam_df), new_family, len(new_fam_df), len(csic_benign),
    )

    windows: list[StreamWindow] = []

    # ── W1: Stable baseline ───────────────────────────────────────────────────
    w1 = pd.concat([
        _sample(benign, n_benign, rng),
        _sample(known_fam_df, n_attack, rng),
    ], ignore_index=True)
    windows.append(StreamWindow("W1", "Stable baseline", w1,
                                n_labeled_malicious=n_attack,
                                n_labeled_benign=max(1, n_benign // 10)))

    # ── W2: Baseline continuation ─────────────────────────────────────────────
    w2 = pd.concat([
        _sample(benign, n_benign, rng),
        _sample(known_fam_df, n_attack, rng),
    ], ignore_index=True)
    windows.append(StreamWindow("W2", "Baseline continuation", w2,
                                n_labeled_malicious=n_attack,
                                n_labeled_benign=max(1, n_benign // 10)))

    # ── W3: Benign drift begins ───────────────────────────────────────────────
    w3 = pd.concat([
        _sample(benign, n_benign, rng),
        _sample(known_fam_df, n_attack, rng),
    ], ignore_index=True)
    windows.append(StreamWindow("W3", "Benign drift begins", w3,
                                n_labeled_malicious=n_attack,
                                n_labeled_benign=max(1, n_benign // 10)))

    # ── W4: New family introduced (sparse labels) ─────────────────────────────
    n4_new = min(50, len(new_fam_df))
    w4 = pd.concat([
        _sample(benign, n_benign, rng),
        _sample(known_fam_df, n_attack // 2, rng),
        _sample(new_fam_df, n4_new, rng),
    ], ignore_index=True)
    windows.append(StreamWindow("W4", f"{new_family} introduced", w4,
                                n_labeled_malicious=min(5, n4_new),
                                n_labeled_benign=max(1, n_benign // 20)))

    # ── W5: More new family + drift continues ─────────────────────────────────
    n5_new = min(120, len(new_fam_df))
    w5 = pd.concat([
        _sample(benign, n_benign, rng),
        _sample(known_fam_df, n_attack // 2, rng),
        _sample(new_fam_df, n5_new, rng),
    ], ignore_index=True)
    windows.append(StreamWindow("W5", f"More {new_family}", w5,
                                n_labeled_malicious=min(50, n5_new),
                                n_labeled_benign=max(1, n_benign // 10)))

    # ── W6: Obfuscated escalation ─────────────────────────────────────────────
    n6_obf = min(150, len(obf_df))
    w6 = pd.concat([
        _sample(benign, n_benign, rng),
        _sample(obf_df, n6_obf, rng),
    ], ignore_index=True)
    windows.append(StreamWindow("W6", "Obfuscated escalation", w6,
                                n_labeled_malicious=n6_obf,
                                n_labeled_benign=max(1, n_benign // 10)))

    # ── W7: CSIC domain shift ─────────────────────────────────────────────────
    if len(csic_benign) > 0:
        w7_benign = _sample(csic_benign, n_benign, rng)
        w7_benign["source"] = "csic"
    else:
        w7_benign = _sample(benign, n_benign, rng)
    w7_attack = _sample(known_fam_df, n_attack // 2, rng)
    w7 = pd.concat([w7_benign, w7_attack], ignore_index=True)
    windows.append(StreamWindow("W7", "CSIC domain shift", w7,
                                n_labeled_malicious=len(w7_attack),
                                n_labeled_benign=max(1, n_benign // 20)))

    # ── W8: Mixed advanced (retention check) ─────────────────────────────────
    n8_new = min(50, len(new_fam_df))
    w8 = pd.concat([
        _sample(benign, n_benign, rng),
        _sample(known_fam_df, n_attack // 2, rng),
        _sample(new_fam_df, n8_new, rng),
    ], ignore_index=True)
    windows.append(StreamWindow("W8", "Mixed advanced", w8,
                                n_labeled_malicious=int((w8["label"] == 1).sum()),
                                n_labeled_benign=max(1, n_benign // 10)))

    for w in windows:
        logger.info(
            "  %s %-30s  total=%4d  mal=%3d  ben=%3d  labels_mal=%3d",
            w.window_id, w.name, w.n_total,
            len(w.malicious_df), len(w.benign_df), w.n_labeled_malicious,
        )

    return windows


