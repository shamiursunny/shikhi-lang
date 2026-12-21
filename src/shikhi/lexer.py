"""Tokeniser for Shikhi statements.

Strings use double quotes. Supported escapes are ``\\"``, ``\\\\``, ``\\n`` and ``\\t``;
any other backslash sequence is kept literally so Windows-style paths keep working.
Decoding never round-trips through a byte codec, so Bangla text is always preserved.
"""
from __future__ import annotations

from .errors import ShikhiSyntaxError

_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


class Token(str):
    """A raw token (quotes retained) that remembers its column in the statement."""

    col: int

    def __new__(cls, text: str, col: int) -> Token:
        obj = super().__new__(cls, text)
        obj.col = col
        return obj


def strip_comment(line: str) -> str:
    """Remove a trailing ``# comment`` that is not inside a quoted string."""
    out: list[str] = []
    in_quote = False
    escaped = False
    for ch in line:
        if in_quote:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
            continue
        if ch == '"':
            in_quote = True
        elif ch == "#":
            break
        out.append(ch)
    return "".join(out).strip()


def tokenize(line: str) -> list[Token]:
    """Split one statement into tokens, keeping quotes on string tokens."""
    tokens: list[Token] = []
    i, n = 0, len(line)
    while i < n:
        if line[i].isspace():
            i += 1
            continue
        start = i
        if line[i] == '"':
            i += 1
            closed = False
            while i < n:
                if line[i] == "\\":
                    i += 2
                    continue
                if line[i] == '"':
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ShikhiSyntaxError("unclosed quoted string", column=start,
                                        hint='close the string with a second " character')
        else:
            while i < n and not line[i].isspace():
                i += 1
        tokens.append(Token(line[start:i], start))
    return tokens


def sval(token: str) -> str:
    """Decode a (possibly quoted) token into its string value."""
    if len(token) >= 2 and token[0] == token[-1] == '"':
        inner = token[1:-1]
        out: list[str] = []
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "\\" and i + 1 < len(inner) and inner[i + 1] in _ESCAPES:
                out.append(_ESCAPES[inner[i + 1]])
                i += 2
            else:
                out.append(ch)
                i += 1
        return "".join(out)
    return token.strip('"')


def join_quoted(words: list[str], start: int) -> str:
    return " ".join(sval(w) for w in words[start:]).strip()
