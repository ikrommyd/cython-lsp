from cython_lsp.model import ModuleIndex, Symbol
from cython_lsp.textutil import (
    Seg,
    blank_code,
    block_end,
    chain_before,
    header_end,
    header_text,
    strip_comment,
    word_at,
)


def test_blank_code_keeps_offsets():
    text = "s = '''a\nb''' + \"c\"  # d\nx = r'e' f'{g}'\n"
    code = blank_code(text)
    assert len(code) == len(text)
    assert code.count("\n") == text.count("\n")
    for word in "abcdeg":
        assert word not in code.replace("blank", "")


def test_statement_and_block_ends():
    code = ["def f(a,", "      b):", "    x = (", "1)", "", "    return x", "y = 1"]
    assert header_end(code, 0) == 1
    assert header_end(["f(", "  1,"], 0) == 1  # unbalanced up to the end
    assert block_end(code, 0) == 5
    assert block_end(code, 6) == 6
    assert block_end(code, 9) == 9


def test_header_text():
    lines = ["cdef int f(int a,  # first", "           int b):", "    pass"]
    code = blank_code("\n".join(lines)).split("\n")
    assert header_text(lines, code, 0) == "cdef int f(int a,\n           int b)"
    assert header_text(lines, code, 5) == ""
    assert strip_comment("x = '#'  # note") == "x = '#'"
    assert strip_comment("x = 1   ") == "x = 1"


def test_word_at():
    line = "x = foo.bar + 1e5"
    assert word_at(line, 4) == ("foo", 4, 7)
    assert word_at(line, 7) == ("foo", 4, 7)  # just after the word
    assert word_at(line, 8) == ("bar", 8, 11)
    assert word_at(line, 16) is None  # in a number
    assert word_at(line, 2) is None


def test_chain_before():
    def chain(line, name):
        return chain_before(line, line.rindex(name))

    assert chain("x", "x") == []
    assert chain("a.b().c[0].d", "d") == [
        Seg("a"),
        Seg("b", "call"),
        Seg("c", "index"),
    ]
    assert chain("f(g(x), [1]).h", "h") == [Seg("f", "call")]
    assert chain("(<T*>p).x", "x") == [Seg("<cast>", cast="T")]
    assert chain("a . b", "b") == [Seg("a")]
    assert chain("x..y", "y") is None
    assert chain(".y", "y") is None
    assert chain("x)).y", "y") is None  # unbalanced
    assert chain("(1 + 2).y", "y") is None
    assert chain("0x1f.y", "y") is None
    assert chain("'s'.y", "y") is None
    assert chain("[a][0].y", "y") is None


def test_module_index_helpers():
    text = ")f(a, [b]\nc)\n"  # a stray closing bracket, then one across lines
    code = blank_code(text)
    idx = ModuleIndex("m.pyx", "pyx", text, text.split("\n"), code, code.split("\n"))
    assert idx.position(idx.offset(1, 1)) == (1, 1)
    assert idx.enclosing_bracket(idx.offset(0, 7)) == ("[", 6, 8)
    assert idx.enclosing_bracket(idx.offset(1, 0)) == ("(", 2, 11)
    assert idx.enclosing_bracket(idx.offset(1, 2)) is None
    hidden = Symbol("h", "variable", "m.pyx", 0, 0)
    idx.add(hidden, listed=False)
    assert idx.symbols["h"] == [hidden]
    assert idx.children == []
    assert idx.scope_at(5) is None
    assert idx.class_at(-1) is None
