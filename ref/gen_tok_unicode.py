"""Sinh các dải Unicode đóng dùng khi tách đoạn."""

import unicodedata
from pathlib import Path


OUTPUT = Path(__file__).resolve().parents[1] / "crates/llmk-consts/src/tok/unicode.rs"
VERSION = "15.0.0"


def tables():
    groups = {"LETTER_MARK": [], "MARK": [], "LETTER_BOTH": [], "LETTER_TITLE": [], "NUMBER": [], "WHITE": []}

    def add(ranges, code):
        if ranges and ranges[-1][1] + 1 == code:
            ranges[-1] = (ranges[-1][0], code)
        else:
            ranges.append((code, code))

    for code in range(0x110000):
        full = unicodedata.category(chr(code))
        category = full[0]
        # `gpt-4o` phân biệt chữ hoa, chữ thường và chữ không phân hoa thường.
        if full in ("Lm", "Lo"):
            add(groups["LETTER_BOTH"], code)
        elif full == "Lt":
            add(groups["LETTER_TITLE"], code)
        if category in "LM":
            add(groups["LETTER_MARK"], code)
            # `qwen2` không coi dấu tổ hợp là chữ.
            if category == "M":
                add(groups["MARK"], code)
        elif category == "N":
            add(groups["NUMBER"], code)
        # isspace() nhận cả U+001C–001F. Phép đo cho thấy chúng đi cùng dấu !.
        elif category == "Z" or 0x09 <= code <= 0x0D or code == 0x85:
            add(groups["WHITE"], code)
    return groups


def main():
    if unicodedata.unidata_version != VERSION:
        raise SystemExit(
            f"Cần Unicode {VERSION} (Python 3.12), "
            f"đang dùng Unicode {unicodedata.unidata_version}."
        )

    lines = [f"// file sinh, đừng sửa tay. ref/gen_tok_unicode.py, Unicode {VERSION}."]
    for name, ranges in tables().items():
        lines.extend(["", "#[rustfmt::skip]", f"pub const {name}: &[(u32, u32)] = &["])
        pairs = [f"(0x{lo:04X}, 0x{hi:04X})," for lo, hi in ranges]
        for i in range(0, len(pairs), 4):
            lines.append("    " + " ".join(pairs[i:i + 4]))
        lines.append("];")
    OUTPUT.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
