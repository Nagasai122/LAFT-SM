"""Shared SQL preprocessing utilities used by the tokeniser and CSIC extractor."""

from __future__ import annotations

import re
import unicodedata
import urllib.parse
from typing import List

_HEX_LITERAL = re.compile(r"0x([0-9A-Fa-f]+)")
_BLOCK_COMMENT_PATTERN = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_PATTERN  = re.compile(r"--[^\r\n]*")   # strips -- … to end-of-line (A4 mitigation)
_STRING_LITERAL_PATTERN = re.compile(r"('|\")(.*?)(\1)", re.DOTALL)

# ── Deobfuscation patterns ────────────────────────────────────────────────────

# CHAR(N) / CHR(N) → chr(N)  e.g. CHAR(83)||CHAR(69)||CHAR(76) → SEL
_CHAR_FUNC_PATTERN = re.compile(r"\b(?:CHAR|CHR)\s*\(\s*(\d+)\s*\)", re.IGNORECASE)

# CONCAT with only quoted-string args → flatten to bare keyword
# e.g. CONCAT('UN','ION') → UNION
_CONCAT_STR_PATTERN = re.compile(
    r"\bCONCAT\s*\(\s*((?:\'[^\']*\'|\"[^\"]*\")\s*"
    r"(?:,\s*(?:\'[^\']*\'|\"[^\"]*\")\s*)*)\)",
    re.IGNORECASE | re.DOTALL,
)

# Pipe / plus concat on quoted strings: 'A'||'B' or 'A'+'B' → bare AB
_STR_PIPE_PLUS = re.compile(r"'([^']*)'\s*(?:\|\||[+])\s*'([^']*)'", re.IGNORECASE)


def _decode_hex_literal(match: re.Match) -> str:
    try:
        decoded = bytes.fromhex(match.group(1)).decode("latin-1")
    except ValueError:
        return match.group(0)
    decoded = "".join(ch if ch.isprintable() else " " for ch in decoded)
    return " hex_literal " + decoded + " "


def _replace_string_literal(match: re.Match) -> str:
    quote = match.group(1)
    return f"{quote}STR{quote}"


def _expand_char_func(m: re.Match) -> str:
    """CHAR(83) → S.  Quote chars (', ", `) become a space to avoid parse confusion."""
    try:
        n = int(m.group(1))
        if n in (34, 39, 96):          # ", ', ` — don't expand to avoid unbalanced quotes
            return " "
        return chr(n) if 0x20 <= n <= 0x7E else " "
    except (ValueError, OverflowError):
        return m.group(0)


def _flatten_concat_str(m: re.Match) -> str:
    """CONCAT('UN','ION') → UNION (unquoted so it isn't masked as a string literal)."""
    parts = re.findall(r"'([^']*)'|\"([^\"]*)\"|`([^`]*)`", m.group(1))
    flat  = "".join(p[0] or p[1] or p[2] for p in parts)
    return flat if flat.strip() else m.group(0)


def _apply_pipe_plus_concat(q: str) -> str:
    """Flatten quoted-string pipe/plus concat: 'UN'||'ION' or 'SEL'+'ECT' → bare UNION/SELECT."""
    for _ in range(20):
        new_q = _STR_PIPE_PLUS.sub(lambda m: m.group(1) + m.group(2), q)
        if new_q == q:
            break
        q = new_q
    return q


def normalize_query(query: str) -> str:
    """Normalize a SQL payload string before tokenization.

    Deobfuscation pipeline (order matters):
      1. NFKC — full-width/compat chars → ASCII (A5)
      2. Pipe/plus string concat pass 1 — catches literal '+' before URL decode
      3. URL decode pass 1 (unquote, not unquote_plus) — %2B → +, preserves '+' signs
      4. Pipe/plus string concat pass 2 — catches '+' revealed by %2B decode
      5. URL decode pass 2 (unquote_plus) — remaining %XX + form-encoded + → space
      6. CHAR(N)/CHR(N) expansion — CHAR(83) → S
      7. Char-by-char || / + collapse — U||N||I||O||N → UNION
      8. Line-comment strip (A4)
      9. Block-comment strip — UN/**/ION → UNION
     10. CONCAT(str, str) flatten — CONCAT('UN','ION') → UNION
     11. Hex literal expand — 0x53454c454354 → SELECT
     12. String literal masking — 'arbitrary' → 'STR'
     13. Whitespace normalize + lowercase
    """
    q = str(query)

    # NFKC first so subsequent patterns see ASCII-equivalent forms (A5 mitigation)
    q = unicodedata.normalize("NFKC", q)

    # Pipe/plus concat before first URL decode — catches literal '+' SQL concat,
    # e.g. 'SEL'+'ECT' → SELECT, before unquote_plus turns '+' into space
    q = _apply_pipe_plus_concat(q)

    # First URL decode: use unquote (not unquote_plus) so '+' signs are preserved
    # for the second pipe/plus pass below. Handles %55NION → UNION, %2B → +.
    q = urllib.parse.unquote(q)

    # Pipe/plus concat pass 2 — catches '+' that was URL-encoded as %2B,
    # e.g. 'SEL'%2B'ECT' → (after unquote) 'SEL'+'ECT' → SELECT
    q = _apply_pipe_plus_concat(q)

    # Second URL decode with unquote_plus: form-encoded '+' → space, remaining %XX
    q = urllib.parse.unquote_plus(q)

    # CHAR(N)/CHR(N) → actual character (safe ASCII only, quotes become space)
    q = _CHAR_FUNC_PATTERN.sub(_expand_char_func, q)

    # Collapse char-by-char concatenation produced by CHAR() expansion,
    # e.g. U||N||I||O||N → UNION (up to 30 iters for long chains)
    for _ in range(30):
        new_q = re.sub(r"([A-Za-z0-9])\s*(?:\|\||[+])\s*([A-Za-z0-9])", r"\1\2", q)
        if new_q == q:
            break
        q = new_q

    # Strip -- line comments before newline→space (A4 mitigation)
    q = _LINE_COMMENT_PATTERN.sub("", q)
    q = q.replace("\r", " ").replace("\n", " ")

    # Strip /* */ block comments: UN/**/ION → UNION
    q = _BLOCK_COMMENT_PATTERN.sub("", q)

    # Flatten CONCAT with only string-literal args: CONCAT('UN','ION') → UNION
    q = _CONCAT_STR_PATTERN.sub(_flatten_concat_str, q)

    # Expand hex literals: 0x53454c454354 → ' hex_literal SELECT '
    q = _HEX_LITERAL.sub(_decode_hex_literal, q)

    # Mask remaining string literals: 'arbitrary_value' → 'STR'
    q = _STRING_LITERAL_PATTERN.sub(_replace_string_literal, q)

    q = re.sub(r"\s+", " ", q).strip()
    return q.lower()


def improved_tokenize(query: str) -> List[str]:
    """Tokenize a normalized SQL query into SQL-aware tokens."""
    token_pattern = re.compile(
        r"(--[^\n]*)|(/\*.*?\*/)|(\'.*?\')|(\".*?\")|(\b\w+\b)|([^\w\s])",
        re.UNICODE | re.DOTALL,
    )
    tokens = token_pattern.findall(query)
    return [tok[0] or tok[1] or tok[2] or tok[3] or tok[4] or tok[5] for tok in tokens]
