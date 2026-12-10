"""Structural-obfuscation training augmentation.

The false negatives of the Obfuscated family cluster around three patterns that the marker rules detect only in
part and that the FastText and attention pathway sees too rarely during training:
  - CHAR()-concatenation literal obfuscation (char(111)||char(77)||...)
  - whitespace-inflated tautology variants ('1  )   and 7533  =  7533 ...')
  - generalized X=X tautologies with an arbitrary matching value instead of
    the literal 1=1 every other family's malicious queries tend to use

This module synthesizes additional training rows by applying one of these
three transforms to a fraction of existing malicious queries, as the prefix
augmentation (laftsm.data.prefix_augmentation) does: rows are added, not
replaced, so the model still sees the original clean malicious queries too.
"""
from __future__ import annotations

import random
import re

import pandas as pd

_OP_RE = re.compile(r"(=|\(|\)|\bAND\b|\bOR\b)", re.IGNORECASE)
_QUOTED_WORD_RE = re.compile(r"'([a-zA-Z]{2,8})'")
_TAUTOLOGY_1EQ1_RE = re.compile(r"1\s*=\s*1")


def _whitespace_inflate(query: str, rng: random.Random) -> str:
    """Pad operators/parens/keywords with extra spaces, mirroring the
    whitespace-heavy variants observed in real Obfuscated training rows."""
    def _pad(m: re.Match) -> str:
        return " " * rng.randint(2, 4) + m.group(0) + " " * rng.randint(2, 4)
    return _OP_RE.sub(_pad, query)


def _char_encode_literal(query: str, rng: random.Random) -> str:
    """Replace one short quoted string literal with an equivalent CHAR()
    concatenation, mirroring char(111)||char(77)||... obfuscation."""
    m = _QUOTED_WORD_RE.search(query)
    if not m:
        return query
    literal = m.group(1)
    char_expr = "||".join(f"CHAR({ord(c)})" for c in literal)
    return query[: m.start()] + char_expr + query[m.end() :]


def _generalize_tautology(query: str, rng: random.Random) -> str:
    """Replace a literal 1=1 tautology with an arbitrary matching value, or
    append one as a blind-injection-style suffix if none is present --
    mirrors real Obfuscated fuzzer output like '...and 7533 = 7533...'."""
    n = rng.randint(1000, 9999)
    new_query, count = _TAUTOLOGY_1EQ1_RE.subn(f"{n}={n}", query)
    if count == 0:
        new_query = f"{query} and {n}={n}"
    return new_query


_TRANSFORMS = (_whitespace_inflate, _char_encode_literal, _generalize_tautology)


def augment_with_structural_obfuscation(
    train_df: pd.DataFrame,
    fraction: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """Return train_df with extra rows: for `fraction` of malicious training
    queries, an additional augmented copy is added with one of three
    obfuscation transforms applied. Rows where the transform is a no-op
    (e.g. no quoted literal to CHAR()-encode) are skipped rather than added
    as a duplicate of the original.
    """
    rng = random.Random(seed)

    malicious = train_df[train_df["label"] == 1]
    if malicious.empty:
        return train_df.reset_index(drop=True)

    n_aug = int(len(malicious) * fraction)
    sampled_idx = rng.sample(list(malicious.index), min(n_aug, len(malicious)))

    aug_rows = []
    for idx in sampled_idx:
        row = train_df.loc[idx].copy()
        transform = rng.choice(_TRANSFORMS)
        new_query = transform(str(row["query"]), rng)
        if new_query != row["query"]:
            row["query"] = new_query
            aug_rows.append(row)

    if not aug_rows:
        return train_df.reset_index(drop=True)

    aug_df = pd.DataFrame(aug_rows)
    combined = pd.concat([train_df, aug_df], ignore_index=True)
    return combined
