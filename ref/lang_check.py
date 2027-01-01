"""Mọi chữ tiếng Việt in ra cho người dùng phải có bản tiếng Anh đi kèm (CLAUDE.md).

    python -X utf8 ref/lang_check.py

Tìm chuỗi có dấu tiếng Việt trong mã Rust ngoài test. Chuỗi đạt khi nằm trong `tr!`, `text!`, `say!`, `show!`,
`put!` hay `putln!` của `llmk_env` và có chuỗi tiếng Anh ngay sau. Câu cho người viết code (`expect`, `assert!`,
`panic!`) và các chuỗi trong `KEPT` được giữ nguyên.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIET = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)
BOTH = ("tr!(", "text!(", "say!(", "show!(", "put!(", "putln!(")
BUGS = (".expect(", ".expect_err(", "assert!(", "assert_eq!(", "debug_assert!(", "debug_assert_eq!(", "panic!(",
        "unreachable!(")
# (đuôi đường dẫn, chuỗi): không phải câu cho người dùng, hoặc là khoá đã lưu xuống file.
KEPT = {
    ("llmk-cli/src/tune.rs", '"cpu ({threads} luồng)"'),  # khoá `device` trong .llmk-tune
    ("llmk-env/src/lib.rs", None),  # mặc định của registry, dịch ở `shown`
}


def tokens(text):
    """(loại, đầu, cuối) của chuỗi, ký tự và chú thích."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(("note", i, j))
            i = j
        elif text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            out.append(("note", i, j))
            i = j
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(("str", i, j + 1))
            i = j + 1
        elif c == "r" and not (i and (text[i - 1].isalnum() or text[i - 1] == "_")) and re.match(r'r#*"', text[i:i + 12]):
            marks = re.match(r'r(#*)"', text[i:i + 12])
            end = '"' + marks.group(1)
            j = text.find(end, i + len(marks.group(0)))
            out.append(("str", i, j + len(end)))
            i = j + len(end)
        elif c == "'":
            one = re.match(r"'(\\.[^']*|[^'\\])'", text[i:i + 12])
            if one:
                out.append(("char", i, i + len(one.group(0))))
                i += len(one.group(0))
            else:
                i += 1
        else:
            i += 1
    return out


def test_only(path):
    name = path.as_posix()
    return any(part in name for part in ("/tests/", "_tests", "_cases", "/examples/", "/benches/")) or name.endswith("tests.rs")


def test_spans(text, toks):
    """Các vùng chỉ biên dịch khi test: item ngay sau `#[cfg(test)]` hoặc `#[test]`."""
    jump = {a: b for _, a, b in toks}
    spans = []
    for mark in re.finditer(r"#\[(cfg\(test\)|test)\]", text):
        if any(a <= mark.start() < b for _, a, b in toks):
            continue
        depth, k = 0, mark.end()
        while k < len(text):
            if k in jump:
                k = jump[k]
                continue
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    break
            elif text[k] == ";" and depth == 0:
                break
            k += 1
        spans.append((mark.start(), k + 1))
    return spans


def caller(text, toks, at):
    """Tên lời gọi bao quanh vị trí `at`, như `llmk_env::text!(`."""
    back = {b - 1: a for _, a, b in toks}
    depth, k = 0, at - 1
    while k >= 0:
        if k in back:
            k = back[k] - 1
            continue
        c = text[k]
        if c in ")]}":
            depth += 1
        elif c in "([{":
            if depth == 0:
                name = re.search(r"([A-Za-z_][A-Za-z0-9_:]*!?|\.\s*[A-Za-z_][A-Za-z0-9_]*)\s*$", text[max(0, k - 80):k])
                return (name.group(1).replace(" ", "") if name else "") + c
            depth -= 1
        elif c == ";" and depth == 0:
            return ";"
        k -= 1
    return ""


def missing():
    out = []
    for path in sorted((ROOT / "crates").rglob("*.rs")):
        if test_only(path):
            continue
        tail = path.relative_to(ROOT / "crates").as_posix()
        if (tail, None) in KEPT:
            continue
        text = path.read_bytes().decode("utf8").replace("\r\n", "\n")
        toks = tokens(text)
        skip = test_spans(text, toks)
        strings = [tok for tok in toks if tok[0] == "str"]
        for n, (_, a, b) in enumerate(strings):
            lit = text[a:b]
            if not VIET.search(lit) or any(x <= a < y for x, y in skip) or (tail, lit) in KEPT:
                continue
            name = caller(text, toks, a)
            if name in BUGS:
                continue
            after = strings[n + 1] if n + 1 < len(strings) else None
            twin = after and re.fullmatch(r"\s*,\s*", text[b:after[1]]) and not VIET.search(text[after[1]:after[2]])
            if name.split("::")[-1] in BOTH and twin:
                continue
            out.append(f"{tail}:{text.count(chr(10), 0, a) + 1}: {lit[:80]}")
    return out


if __name__ == "__main__":
    left = missing()
    for line in left:
        print(line)
    print(f"{len(left)} chuỗi tiếng Việt chưa có bản tiếng Anh")
    sys.exit(1 if left else 0)
