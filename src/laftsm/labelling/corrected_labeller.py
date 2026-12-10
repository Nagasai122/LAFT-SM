"""Corrected family labeller of P03, built from DEV rows of the P02 sample only.

The original labeller (`src/data/loader.py`, `_FAMILY_PATTERNS`, frozen) is
reproduced rule for rule and in its order. Each addition carries a change
id (K1 ... ) that `stages/P03/tables/changes.csv` ties to the DEV rows that
show the defect. Writing-style patterns (comment, hexadecimal literal,
character-code function, percent-encoding, concatenation) assign no family:
obfuscation is an attribute. The fall-through class is "Residual".

First match wins, as in the original. The query is upper-cased first, as in
the original. No pattern is taken from a TEST row.
"""
import re

RESIDUAL = "Residual"

# (family, change id or "orig", pattern). Order is the order of evaluation.
RULES = [
    ("Piggy-Backed", "orig", r";\s*(?:INSERT|UPDATE|DELETE|DROP|CREATE|EXEC|ALTER)\b"),
    ("Time-Based", "orig", r"SLEEP\s*\(|BENCHMARK\s*\(|WAITFOR\s+DELAY|PG_SLEEP\b|UTL_HTTP\b|DBMS_PIPE\b"),
    # K1: delay by heavy work: a row count over a product of three or more tables
    ("Time-Based", "K1",
     r"COUNT\s*\(\s*\*\s*\)\s+FROM\s+[\w.$]+(?:\s+(?:AS\s+)?\w+)?\s*,\s*[\w.$]+(?:\s+(?:AS\s+)?\w+)?\s*,"),
    # K2: delay by heavy work: a series, a repeated string or a random blob of
    # a million elements or more
    ("Time-Based", "K2",
     r"GENERATE_SERIES\s*\(\s*\d+\s*,\s*\d{7,}\s*\)|REPEAT\s*\(.*,\s*\d{7,}\s*\)|RANDOMBLOB\s*\(\s*\d{7,}"),
    ("Error-Based", "orig", r"EXTRACTVALUE\s*\(|UPDATEXML\s*\(|\bXP_\w+|UTL_INADDR\b|FLOOR\s*\(.*RAND\s*\("
                            r"|POLYGON\s*\(|LINESTRING\s*\("),
    # K3: a string that holds a sub-select is forced into a number; the
    # conversion error carries the data
    ("Error-Based", "K3",
     r"CAST\s*\(.*\bAS\s+NUMERIC\b|\d+\s+IN\s*\(\s*\(\s*CHAR\s*\(|\d+\s*=\s*\(\s*'[^']*'\s*\|\|\s*\(\s*SELECT\b"),
    # K4: functions whose error message returns their argument
    ("Error-Based", "K4", r"\bXMLTYPE\s*\(|\bCTXSYS\.DRITHSX\.SN\b|\bDBMS_UTILITY\.SQLID_TO_SQLHASH\b"),
    # K5: arithmetic overflow that reports the operand
    ("Error-Based", "K5", r"\bEXP\s*\(\s*~|\*\s*\(\s*IF\s*\(.*\d{19,}"),
    # K6: an error raised in one branch of a condition (division by zero, a
    # sub-select of more than one row, a series with a zero step)
    ("Error-Based", "K6",
     r"\bELSE\s+\d+\s*/\s*\(\s*SELECT\s+0\s*\)|\bELSE\s+\d+\s*\*\s*\(\s*SELECT\s+\d+\s+FROM\s+INFORMATION_SCHEMA\."
     r"|GENERATE_SERIES\s*\(\s*\d+\s*,\s*\d+\s*,\s*CASE\b"),
    ("Union-Based", "orig", r"UNION\s+(?:ALL\s+)?SELECT\b"),
    ("Tautology", "orig", r"OR\s+['\"]?1['\"]?\s*=\s*['\"]?1|OR\s+TRUE\b|AND\s+1\s*=\s*1\b"),
    # K7: OR with a number equal to itself, for any number
    ("Tautology", "K7", r"\bOR\s+(\d+)\s*=\s*\1\b"),
    ("Blind-Conditional", "orig", r"\bELT\s*\(|\bMAKE_SET\s*\(|\bCASE\s+WHEN\b|\bIF\s*\(\s*\(|ORDER\s+BY\s+\d+\s*--"
                                  r"|\bGENERATE_SERIES\b"),
    # K8: AND with a comparison of two constants (a probe of a condition)
    ("Blind-Conditional", "K8", r"\bAND\s+(?:\d+\s*=\s*\d+|'[^']*'\s*=\s*'[^']*|\"[^\"]*\"\s*=\s*\"[^\"]*)"),
]
_COMPILED = [(fam, cid, re.compile(pat, re.IGNORECASE)) for fam, cid, pat in RULES]
CHANGE_IDS = [cid for _, cid, _ in RULES if cid != "orig"]


def assign_with_rule(query: str, without: str = "") -> tuple:
    """(family, id of the rule that fired). `without` leaves one change out."""
    q = query.upper()
    for fam, cid, pat in _COMPILED:
        if cid != without and pat.search(q):
            return fam, cid
    return RESIDUAL, "fall-through"


def assign_family(query: str) -> str:
    return assign_with_rule(query)[0]
