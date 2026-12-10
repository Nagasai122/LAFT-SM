"""Compare a recomputed ledger with the reported one, key by key.

The reported ledger is ``<reference>/ledger_<stage>.csv`` (``paths.reference_results``); the recomputed one is
``<output>/stages/P23/ledger_<stage>.csv``. Keys must be unique in both. The columns ``value``, ``k``, ``n`` and
``sd_across_seeds`` must be equal exactly (two missing values count as equal). A changed key, a reported key that was
not recomputed and a recomputed key that was not reported all count as differences. Stages whose values are measured
again in every run (the latencies of P20) are reported but their changed values do not count as differences.

A difference is structural when the recomputed ledger does not have the reported shape: a reported key that was not
recomputed, a recomputed key that was not reported, or a missing value where the reported ledger has one. A structural
difference marks an incomplete or malformed output under any configuration, P20 included.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from laftsm.runtime import PATHS

COLUMNS = ["value", "k", "n", "sd_across_seeds"]
MEASURED_AGAIN = frozenset({"P20"})


@dataclass(frozen=True)
class StageComparison:
    stage: str
    reported_keys: int
    recomputed_keys: int
    equal_keys: int
    differing_keys: tuple[str, ...]
    not_recomputed: tuple[str, ...]
    not_reported: tuple[str, ...]
    largest_value_difference: float
    missing_values: tuple[str, ...] = ()

    @property
    def structural(self) -> bool:
        return bool(self.not_recomputed or self.not_reported or self.missing_values)

    @property
    def counts_as_difference(self) -> bool:
        return self.structural or (self.stage not in MEASURED_AGAIN and bool(self.differing_keys))


def _read(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path)
    duplicated = sorted(set(table.loc[table["key"].duplicated(), "key"]))
    if duplicated:
        raise ValueError(f"duplicate ledger keys in {path}: {', '.join(map(str, duplicated[:5]))}")
    return table.set_index("key")


def compare_stage(stage: str, recomputed: Path, reported: Path) -> StageComparison:
    new = _read(recomputed / f"ledger_{stage}.csv")
    old = _read(reported / f"ledger_{stage}.csv")
    shared = new.index.intersection(old.index)
    a, b = new.loc[shared, COLUMNS].astype(float), old.loc[shared, COLUMNS].astype(float)
    equal = ((a == b) | (a.isna() & b.isna())).all(axis=1)
    diff = (a["value"] - b["value"]).abs()
    lost = a["value"].isna() & b["value"].notna()
    return StageComparison(stage, len(old), len(new), int(equal.sum()), tuple(shared[~equal.to_numpy()]),
                           tuple(old.index.difference(new.index)), tuple(new.index.difference(old.index)),
                           float(diff.max()) if len(diff) and diff.notna().any() else 0.0,
                           tuple(shared[lost.to_numpy()]))


def compare(stages: list[str] | None = None, recomputed: Path | None = None,
            reported: Path | None = None) -> list[StageComparison]:
    """Compare the named stages (default: every reported ledger file)."""
    recomputed = PATHS.stage("P23") if recomputed is None else Path(recomputed)
    reported = PATHS.reference if reported is None else Path(reported)
    if not stages:
        stages = [f.stem.removeprefix("ledger_") for f in sorted(reported.glob("ledger_*.csv"))]
    return [compare_stage(s, recomputed, reported) for s in stages]


def describe(c: StageComparison) -> str:
    note = " (measured again in every run; not compared)" if c.stage in MEASURED_AGAIN else ""
    return (f"{c.stage}: {c.equal_keys} of {c.reported_keys} reported keys equal, {len(c.differing_keys)} differ, "
            f"{len(c.not_recomputed)} not recomputed, {len(c.not_reported)} not reported, {len(c.missing_values)} "
            f"without a value; largest value difference {c.largest_value_difference:.3g}{note}")
