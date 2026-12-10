"""Unit tests for the SQL-aware tokeniser (laftsm.models.tokeniser)."""

import pytest

from laftsm.models.tokeniser import tokenize_sql, tokenize_dataframe


# ── Numeric normalisation ─────────────────────────────────────────────────────

def test_integer_becomes_num():
    tokens = tokenize_sql("SELECT 1")
    assert "NUM" in tokens


def test_float_becomes_num():
    tokens = tokenize_sql("SELECT 3.14 FROM t")
    assert "NUM" in tokens


def test_hex_literal_normalised():
    # normalize_query decodes 0x41→"a" and 0xFF→"ÿ" before tokenisation,
    # so the raw hex pattern is converted to IDENT tokens (never HEX_LITERAL).
    tokens = tokenize_sql("0x41 OR 0xFF")
    assert "IDENT" in tokens   # decoded hex text token
    assert "or" in tokens      # OR between the hex values is preserved


# ── SQL keyword preservation ──────────────────────────────────────────────────
#
# Regression coverage: the >=6-character
# "long alphanumeric -> IDENT" rule used to fire before the SQL_TERMS check,
# silently collapsing 23 of the 64 SQL_TERMS entries (select, delete,
# insert, update, create, having, exists, waitfor, pg_sleep, benchmark,
# extractvalue, updatexml, ...) into the same generic IDENT token as an
# arbitrary >=6-character identifier -- making them indistinguishable to
# the embedding layer despite being the primary injection-signal tokens for
# several attack families (waitfor/pg_sleep/benchmark for Time-Based,
# extractvalue/updatexml for Error-Based). Every SQL_TERMS entry must now
# survive tokenisation as itself, regardless of length.

def test_sql_keywords_preserved():
    tokens = tokenize_sql("SELECT * FROM users WHERE id = 1")
    lowered = [t.lower() for t in tokens]
    assert "select" in lowered
    assert "from" in lowered
    assert "where" in lowered
    # "users" (table name) and "id" (column name) are legitimate non-keyword
    # identifiers and correctly still become IDENT -- the fix only exempts
    # SQL_TERMS from the length-based collapse, not identifiers generally.
    assert lowered.count("ident") == 2


@pytest.mark.parametrize("keyword", [
    "select", "delete", "insert", "update", "create", "having", "exists",
    "waitfor", "pg_sleep", "benchmark", "extractvalue", "updatexml",
    "distinct", "coalesce", "convert", "concat", "between", "execute",
    "substr", "substring", "make_set", "offset",
])
def test_long_sql_keywords_not_collapsed_to_ident(keyword):
    """Every SQL_TERMS entry of length >=6 must tokenise to itself, not IDENT."""
    assert len(keyword) >= 6
    tokens = tokenize_sql(keyword)
    assert tokens == [keyword]


def test_long_non_keyword_identifier_still_collapses():
    # A genuine >=6-char identifier that is NOT a SQL keyword must still
    # collapse to IDENT -- the fix narrows the rule to exempt SQL_TERMS,
    # it does not disable IDENT collapsing generally.
    tokens = tokenize_sql("select * from mytablename123")
    assert "IDENT" in tokens
    assert "mytablename123" not in tokens


def test_union_preserved():
    tokens = tokenize_sql("1 UNION SELECT username FROM users")
    lowered = [t.lower() for t in tokens]
    assert "union" in lowered
    assert "select" in lowered


def test_sleep_preserved():
    tokens = tokenize_sql("1'; SLEEP(5)--")
    lowered = [t.lower() for t in tokens]
    assert "sleep" in lowered


# ── IDENT substitution ───────────────────────────────────────────────────────

def test_long_alphanumeric_becomes_ident():
    tokens = tokenize_sql("SELECT abcdefghij FROM t")
    # "abcdefghij" is 10 chars, not a SQL keyword → IDENT
    assert "IDENT" in tokens


def test_short_and_long_known_words_preserved():
    tokens = tokenize_sql("select id from t where id = 1")
    lowered = [t.lower() for t in tokens]
    assert "select" in lowered   # 6-char keyword: preserved (fixed; was collapsed to IDENT)
    assert "from" in lowered     # 4-char keyword: always preserved
    assert "where" in lowered    # 5-char keyword: always preserved


# ── Comment stripping (obfuscation) ──────────────────────────────────────────

def test_inline_comment_stripped():
    # UN/**/ION should tokenise to include 'union' after comment removal
    tokens = tokenize_sql("UN/**/ION SEL/**/ECT 1")
    joined = " ".join(tokens)
    assert "union" in joined.lower() or "select" in joined.lower()


# ── Empty and edge inputs ─────────────────────────────────────────────────────

def test_empty_string_returns_list():
    result = tokenize_sql("")
    assert isinstance(result, list)


def test_whitespace_only_returns_list():
    result = tokenize_sql("   ")
    assert isinstance(result, list)


def test_single_quote_does_not_crash():
    result = tokenize_sql("'")
    assert isinstance(result, list)


# ── tokenize_dataframe ────────────────────────────────────────────────────────

def test_tokenize_dataframe_length():
    queries = ["SELECT 1", "UNION SELECT 2", "' OR '1'='1"]
    results = tokenize_dataframe(queries)
    assert len(results) == 3


def test_tokenize_dataframe_each_is_list():
    queries = ["SELECT 1", "SLEEP(5)"]
    for token_list in tokenize_dataframe(queries):
        assert isinstance(token_list, list)


# ── Tautology pattern ─────────────────────────────────────────────────────────

def test_tautology_tokens():
    # "' OR '1'='1" has OR inside a string literal ' OR ' which normalize_query
    # converts to 'STR', absorbing the OR. Use a bare tautology instead.
    tokens = tokenize_sql("1 OR 1=1")
    assert any(t.lower() == "or" for t in tokens)


# ── V5 adversarial mitigations ───────────────────────────────────────────────

def test_single_line_comment_stripped_a4():
    """A4-LineComment mitigation: -- comment is stripped before tokenisation."""
    # Attacker wraps injection with newline then -- to hide payload from model
    tokens = tokenize_sql("SELECT 1 -- injected union select password from users")
    lowered = " ".join(tokens)
    # After -- stripping, 'union' and 'select' from the comment are gone
    assert "union" not in lowered
    # 'select' may be IDENT due to 6-char rule, but 'union' (5 chars) would survive
    # confirming -- stripped the rest of the query

def test_single_line_comment_preserves_preceding_payload():
    """A4: payload BEFORE -- must still be tokenised (not lost)."""
    tokens = tokenize_sql("sleep(5)--")
    lowered = [t.lower() for t in tokens]
    assert "sleep" in lowered   # sleep is before --, must survive

def test_fullwidth_unicode_normalised_a5():
    """A5-FullWidth mitigation: NFKC converts full-width chars to ASCII."""
    from laftsm.preprocessing import normalize_query
    # Full-width 'UNION' (U+FF35 U+FF2E U+FF29 U+FF2F U+FF2E)
    full_width = "ＵＮＩＯＮ"
    normalised = normalize_query(full_width)
    assert normalised.strip() == "union"

def test_fullwidth_select_is_tokenised():
    """A5: full-width SELECT should produce same tokens as ASCII SELECT."""
    full_width_select = "ＳＥＬＥＣＴ"  # ＳＥＬＥＣＴ
    tokens_fw = tokenize_sql(full_width_select)
    tokens_ascii = tokenize_sql("SELECT")
    # Both should produce the same token (IDENT due to 6-char rule)
    assert tokens_fw == tokens_ascii
