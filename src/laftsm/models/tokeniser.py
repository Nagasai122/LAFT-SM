import re
from typing import Iterable, List

from laftsm.preprocessing import improved_tokenize, normalize_query

SQL_TERMS = {
    "select", "union", "all", "from", "where", "as", "insert", "into",
    "update", "delete", "drop", "create", "exec", "execute", "alter",
    "case", "when", "then", "else", "end", "and", "or", "not", "on",
    "in", "is", "null", "like", "between", "exists", "order", "by",
    "group", "having", "limit", "offset", "values", "set", "distinct",
    "sleep", "benchmark", "waitfor", "delay", "pg_sleep", "extractvalue",
    "updatexml", "xp_", "char", "concat", "make_set", "elt", "if",
    "coalesce", "convert", "cast", "substr", "substring", "ascii",
    "ord", "mod", "floor", "rand", "true", "false",
}


def tokenize_sql(query: str) -> List[str]:
    """Convert a raw SQL string into a list of FastText-friendly tokens."""
    tokens = improved_tokenize(normalize_query(query))
    output: List[str] = []
    for tok in tokens:
        # Numeric literals
        if re.fullmatch(r"\d+\.\d+", tok) or re.fullmatch(r"\d+", tok):
            output.append("NUM")
        # Hex literals
        elif re.fullmatch(r"0x[0-9A-Fa-f]+", tok):
            output.append("HEX_LITERAL")
        # Long alphanumeric tokens (IDs, hashes) -> generic IDENT to reduce OOV.
        # Must exclude SQL_TERMS: without this check, any >=6-character SQL
        # keyword (select, delete, insert, update, create, having, exists,
        # waitfor, pg_sleep, benchmark, extractvalue, updatexml, ...) is
        # silently collapsed into the same generic IDENT token as an
        # arbitrary table/column name, making it indistinguishable from one
        # to the embedding layer -- 23 of the 64 entries in SQL_TERMS are
        # >=6 characters and were previously affected.
        elif re.fullmatch(r"[A-Za-z0-9]{6,}", tok) and tok not in SQL_TERMS:
            output.append("IDENT")
        # Alphanumeric tokens starting with a letter and containing only alnum/_
        elif re.fullmatch(r"[a-z_][a-z0-9_]*", tok) and tok not in SQL_TERMS:
            output.append("IDENT")
        else:
            output.append(tok.lower())
    return output


def tokenize_dataframe(queries: Iterable[str]) -> List[List[str]]:
    return [tokenize_sql(q) for q in queries]
