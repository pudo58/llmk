"""Kiểm giới hạn cấu trúc mã của workspace.

Chạy từ gốc repo: `python ref/limits.py`. Mã thoát 1 nếu có vi phạm.

- Mỗi file `.rs`/`.py` trong `crates/` và `ref/` tối đa `MAX_LINES` dòng.
- Mỗi hàm tối đa `MAX_FN_LINES` dòng, từ dòng `fn` tới dấu đóng, trừ mã test.
- Mỗi kiểu tối đa `MAX_METHODS` hàm trong các khối `impl` inherent cộng lại; mỗi
  `impl Trait for Kiểu` tính riêng.
- `const` cấp module hoặc trong `impl` chỉ được khai báo trong `crates/llmk-consts`
  (trừ mã test: `tests/`, `benches/`, `examples/`, khối `#[cfg(test)]`, file `tests.rs`).
- Chỉ `crates/llmk-env` được đọc biến môi trường (`std::env::var*`, `env::vars*`).
"""

import pathlib
import re
import sys

MAX_LINES = 650
MAX_FN_LINES = 150
MAX_METHODS = 25
ROOT = pathlib.Path(__file__).resolve().parent.parent


def tokens(src):
    """Trả (kind, text, line) bỏ comment và nội dung chuỗi."""
    i, n, line = 0, len(src), 1
    out = []
    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            i += 1
        elif c.isspace():
            i += 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if src.startswith("/*", i):
                    depth, i = depth + 1, i + 2
                elif src.startswith("*/", i):
                    depth, i = depth - 1, i + 2
                else:
                    line += src[i] == "\n"
                    i += 1
        elif re.match(r'(b|c)?r#*"', src[i:i + 8]):
            m = re.match(r'(b|c)?r(#*)"', src[i:])
            end = '"' + m.group(2)
            j = src.find(end, i + m.end())
            line += src.count("\n", i, j)
            i = j + len(end)
            out.append(("str", "", line))
        elif c == '"' or (c in "bc" and i + 1 < n and src[i + 1] == '"'):
            i += 1 if c == '"' else 2
            while src[i] != '"':
                if src[i] == "\\":
                    i += 1
                line += src[i] == "\n"
                i += 1
            i += 1
            out.append(("str", "", line))
        elif c == "'" or (c == "b" and i + 1 < n and src[i + 1] == "'"):
            k = i + (1 if c == "'" else 2)
            m = re.match(r"(\\(x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|.)|[^\\'])'", src[k:])
            if m:
                i = k + m.end()
                out.append(("char", "", line))
            else:
                m = re.match(r"'[A-Za-z_][A-Za-z0-9_]*", src[i:])
                out.append(("life", m.group(0), line))
                i += m.end()
        elif c.isalpha() or c == "_":
            m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", src[i:])
            out.append(("id", m.group(0), line))
            i += m.end()
        elif c.isdigit():
            m = re.match(r"[0-9][0-9A-Za-z_.]*", src[i:])
            out.append(("num", m.group(0), line))
            i += m.end()
        else:
            if src.startswith("::", i):
                out.append(("p", "::", line))
                i += 2
            else:
                out.append(("p", c, line))
                i += 1
    return out


def test_file(rel):
    parts = rel.parts
    return (
        "tests" in parts
        or "benches" in parts
        or "examples" in parts
        or rel.name == "tests.rs"
        or rel.name.endswith("_tests.rs")
    )


def scan_rust(path, rel, methods, consts, long_fns):
    toks = tokens(path.read_text(encoding="utf-8"))
    is_test = test_file(rel)
    # stack phần tử: (loại, tên kiểu hoặc tên hàm, là test, dòng bắt đầu)
    stack = []
    pending = None  # ("impl", key) | ("mod_test",) | ("other",)
    attr_test = False
    i = 0
    while i < len(toks):
        kind, text, line = toks[i]
        in_test = is_test or any(s[2] for s in stack)
        if text == "#" and i + 1 < len(toks) and toks[i + 1][1] in ("[", "!"):
            j = i + (2 if toks[i + 1][1] == "[" else 3)
            depth, start = 1, j
            while depth:
                depth += {"[": 1, "]": -1}.get(toks[j][1], 0)
                j += 1
            body = [t[1] for t in toks[start:j - 1]]
            if body[:1] == ["cfg"] and "test" in body and "not" not in body:
                attr_test = True
            if body == ["test"]:
                attr_test = True
            i = j
            continue
        if kind == "id" and text == "impl" and pending is None:
            # Gom header đến `{` hoặc `;`.
            j, depth, head = i + 1, 0, []
            while True:
                t = toks[j][1]
                if t == "<":
                    depth += 1
                elif t == ">" and toks[j - 1][1] != "-":
                    depth -= 1
                elif depth == 0 and t in ("{", ";"):
                    break
                head.append(toks[j])
                j += 1
            names = [h[1] for h in head]
            if "for" in names and not (names and names[0] == "for"):
                # impl<..> Trait for Type
                k = names.index("for")
                trait = type_name(head[:k])
                ty = type_name(head[k + 1:])
                key = f"{ty} as {trait}"
            else:
                key = type_name(head)
            pending = ("impl", key, attr_test, line)
            attr_test = False
            i = j
            continue
        if kind == "id" and text == "mod" and toks[i + 2][1] == "{":
            pending = ("mod", None, attr_test, line)
            attr_test = False
            i += 2
            continue
        if kind == "id" and text == "fn":
            top = stack[-1] if stack else None
            if top and top[0] == "impl" and pending is None:
                key = (str(rel), top[1])
                methods.setdefault(key, []).append(toks[i + 1][1])
            pending = ("fn", toks[i + 1][1], attr_test, line)
            attr_test = False
        elif kind == "id" and text == "const" and pending is None and toks[i - 1][1] not in ("*", "<", ","):
            nxt = toks[i + 1][1]
            top = stack[-1][0] if stack else "mod"
            if nxt not in ("fn", "unsafe", "extern", "{") and top in ("mod", "impl") and not (
                in_test or attr_test
            ):
                consts.append((str(rel), line, nxt))
        if text == "{":
            if pending:
                stack.append(pending)
                pending = None
            else:
                stack.append(("block", None, False, line))
            attr_test = False
        elif text == "}":
            what, name, test, first = stack.pop()
            length = line - first + 1
            if what == "fn" and length > MAX_FN_LINES and not (test or in_test):
                long_fns.append((length, str(rel), first, name))
        elif text == ";":
            if pending and pending[0] == "fn":
                pending = None
            attr_test = False
        i += 1


def type_name(head):
    """Tên kiểu cuối cùng ngoài cặp `<...>` của header impl."""
    depth, last = 0, "?"
    for kind, text, _ in head:
        if text == "<":
            depth += 1
        elif text == ">":
            depth -= 1
        elif depth == 0 and kind == "id" and text not in ("dyn", "mut", "const", "unsafe"):
            last = text
    return last


def main():
    long_files, long_fns, methods, consts, env_reads = [], [], {}, [], []
    files = sorted((ROOT / "crates").rglob("*.rs")) + sorted((ROOT / "crates").rglob("*.py"))
    files += sorted((ROOT / "ref").rglob("*.py"))
    for path in files:
        rel = path.relative_to(ROOT)
        if "target" in rel.parts:
            continue
        lines = path.read_text(encoding="utf-8").count("\n")
        if lines > MAX_LINES:
            long_files.append((lines, str(rel)))
        if path.suffix != ".rs":
            continue
        crate = rel.parts[1]
        scan_rust(path, rel, methods, consts if crate != "llmk-consts" else [], long_fns)
        if crate != "llmk-env":
            for n, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if re.search(r"\benv::(var|var_os|vars|vars_os)\b", text):
                    env_reads.append((str(rel), n, text.strip()))
    by_type = {}
    for (rel, key), names in methods.items():
        crate = pathlib.Path(rel).parts[1]
        by_type.setdefault((crate, key), []).extend((rel, n) for n in names)
    fat = sorted(((len(v), k) for k, v in by_type.items() if len(v) > MAX_METHODS), reverse=True)
    for lines, rel in sorted(long_files, reverse=True):
        print(f"dài {lines:5} {rel}")
    for length, rel, line, name in sorted(long_fns, reverse=True):
        print(f"hàm {length:5} {rel}:{line} {name}")
    for count, (crate, key) in fat:
        print(f"method {count:4} {crate}::{key}")
    for rel, line, name in consts:
        print(f"const {rel}:{line} {name}")
    for rel, line, text in env_reads:
        print(f"env {rel}:{line} {text}")
    total = len(long_files) + len(long_fns) + len(fat) + len(consts) + len(env_reads)
    print(
        f"tổng: {len(long_files)} file dài, {len(long_fns)} hàm dài, {len(fat)} kiểu nhiều method, "
        f"{len(consts)} const ngoài llmk-consts, {len(env_reads)} chỗ đọc env"
    )
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
