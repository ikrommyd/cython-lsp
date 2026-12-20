"""Text helpers that work on source with strings and comments blanked out."""

from __future__ import annotations

import keyword
import re
from textwrap import dedent
from typing import NamedTuple

_PREFIX = r"(?:(?<!\w)[rRbBuUfFcC]{1,2})?"
_TRIPLE = r'''"""(?:\\.|[^\\])*?"""|\'\'\'(?:\\.|[^\\])*?\'\'\''''
_SINGLE = r""""(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'"""
_STRING = f"{_PREFIX}(?:{_TRIPLE}|{_SINGLE})"
STRING_OR_COMMENT = re.compile(r"\#[^\n]*|" + _STRING, re.S)
_NOT_NEWLINE = re.compile(r"[^\n]")
# Numbers are matched so that "1e5" does not produce the identifier "e5".
IDENT = re.compile(r"\d[\w.]*|[^\W\d]\w*")
_TAIL_IDENT = re.compile(r"[^\W\d]\w*$")
_CAST = re.compile(r"^\s*<\s*([^\W\d][\w.]*)[\s*&]*\??\s*>")


def blank_code(text: str) -> str:
    """Blank out strings and comments, keeping every offset.

    A string keeps its closing quote, so that ``'-'.join`` is still seen as an
    attribute of something.
    """

    def blank(m: re.Match[str]) -> str:
        s = m.group()
        if s.startswith("#"):
            return _NOT_NEWLINE.sub(" ", s)
        return _NOT_NEWLINE.sub(" ", s[:-1]) + s[-1]

    return STRING_OR_COMMENT.sub(blank, text)


def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def bracket_delta(code_line: str) -> int:
    return sum(map(code_line.count, "([{")) - sum(map(code_line.count, ")]}"))


def header_end(code: list[str], line: int) -> int:
    """Last line of the statement starting at ``line`` (brackets balanced)."""
    depth = 0
    for i in range(line, len(code)):
        depth += bracket_delta(code[i])
        if depth <= 0:
            return i
    return len(code) - 1


def block_end(code: list[str], line: int) -> int:
    """Last line of the block whose header starts at ``line``."""
    if not 0 <= line < len(code):
        return line
    base = indent_of(code[line])
    end = header_end(code, line)
    depth = 0
    for j in range(end + 1, len(code)):
        text = code[j]
        if text.strip():
            if depth <= 0 and indent_of(text) <= base:
                break
            end = j
        depth += bracket_delta(text)
    return end


def strip_comment(line: str) -> str:
    for m in STRING_OR_COMMENT.finditer(line):
        if m.group().startswith("#"):
            return line[: m.start()].rstrip()
    return line.rstrip()


def header_text(lines: list[str], code: list[str], line: int, limit: int = 12) -> str:
    """The declaration starting at ``line``, without its trailing colon."""
    if not 0 <= line < len(lines):
        return ""
    last = min(header_end(code, line), line + limit - 1)
    text = dedent("\n".join(strip_comment(lines[i]) for i in range(line, last + 1)))
    return text.strip().removesuffix(":").rstrip()


class Seg(NamedTuple):
    """One step of an attribute chain such as ``a.b().c``."""

    name: str
    suffix: str | None = None  # 'call' or 'index' applied after the name
    cast: str | None = None  # for "(<T>x).attr": the type T


def word_at(code_line: str, col: int) -> tuple[str, int, int] | None:
    """The identifier at ``col`` (or just before it, at the end of a word)."""
    found = None
    for m in IDENT.finditer(code_line):
        if m.start() > col:
            break
        if m.group()[0].isdigit():
            continue
        if col < m.end():
            return m.group(), m.start(), m.end()
        if col == m.end():
            found = (m.group(), m.start(), m.end())
    return found


def _skip_space(line: str, i: int) -> int:
    while i >= 0 and line[i] in " \t":
        i -= 1
    return i


def chain_before(line: str, start: int) -> list[Seg] | None:
    """The attribute chain in front of the identifier at ``start``.

    ``[]`` means the identifier is not an attribute; None means it is one,
    but of an expression that cannot be followed, such as a literal.
    """
    segs: list[Seg] = []
    while True:
        j = _skip_space(line, start - 1)
        if j < 0 or line[j] != ".":
            break
        if j > 0 and line[j - 1] == ".":
            return None
        j = _skip_space(line, j - 1)
        if j < 0:
            return None
        suffix = None
        if line[j] in ")]":
            close, end = line[j], j
            depth, k = 0, j
            while k >= 0:
                if line[k] in ")]":
                    depth += 1
                elif line[k] in "([":
                    depth -= 1
                    if depth == 0:
                        break
                k -= 1
            if k < 0:
                return None
            suffix = "call" if close == ")" else "index"
            j = _skip_space(line, k - 1)
            m = _TAIL_IDENT.search(line, 0, j + 1) if j >= 0 else None
            if m is not None and keyword.iskeyword(m.group()):  # "return (x).y"
                m = None
            if m is None:
                cast = _CAST.match(line[k + 1 : end]) if close == ")" else None
                if cast is None:
                    return None
                segs.append(Seg("<cast>", cast=cast.group(1)))
                break
        else:
            m = _TAIL_IDENT.search(line, 0, j + 1)
            if m is None:
                return None
        if m.start() > 0 and line[m.start() - 1].isdigit():
            return None
        segs.append(Seg(m.group(), suffix))
        start = m.start()
    segs.reverse()
    return segs
