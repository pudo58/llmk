"""Khuôn chữ cho các script sinh PTX.

Khuôn là PTX viết nguyên văn, thêm ba thứ:

- `<ten>`: thay bằng chuỗi `ten` truyền vào `fill`; khối nhiều dòng thì để `<ten>` riêng một dòng;
- `?ten|dòng` chỉ giữ khi `ten` đúng, `?!ten|dòng` chỉ giữ khi `ten` sai: một khuôn cho hai kernel gần
  trùng nhau;
- `@sum bfly %acc %other 0xffffffff`: cộng `%acc` của 32 luồng một warp (`@max` lấy số lớn nhất). Thêm
  `tight` ở cuối thì viết không có khoảng trắng sau dấu phẩy.
"""

import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent


def warp(op, mode, acc, other, mask="0xffffffff", tight=""):
    """Năm bước xáo trong warp, bước 16 tới 1. Thứ tự cộng cố định nên kết quả luôn trùng bit."""
    comma = "," if tight else ", "
    op = {"sum": "add"}.get(op, op)
    out = ""
    for step in (16, 8, 4, 2, 1):
        out += f"    shfl.sync.{mode}.b32 " + comma.join([other, acc, str(step), "31", mask]) + ";\n"
        out += f"    {op}.f32 " + comma.join([acc, acc, other]) + ";\n"
    return out


def fill(text, **put):
    """Khuôn `text` với các giá trị trong `put`. Dừng nếu còn chỗ chưa điền."""
    out = []
    for line in text.splitlines(True):
        mark = re.match(r"\?(!?)(\w+)\|", line)
        if mark:
            if bool(put[mark[2]]) == bool(mark[1]):
                continue
            line = line[mark.end():]
        if re.match(r"@(sum|max) ", line):
            line = warp(*line[1:].split())
        out.append(line)
    text = "".join(out)
    for name, value in put.items():
        if isinstance(value, str):
            place = f"<{name}>" + ("\n" if value.endswith("\n") else "")
            text = text.replace(place, value)
    left = re.search(r"<[a-z]\w*>|^[?@].*", text, re.M)
    assert not left, f"khuôn còn chỗ chưa điền: {left[0]}"
    return text


def write(name, text):
    """Ghi file `.ptx`. ptxas chỉ nhận ASCII, kể cả trong chú thích."""
    assert text.isascii() and "\r" not in text, f"{name}: có ký tự ngoài ASCII hoặc CRLF"
    (HERE / name).write_bytes(text.encode("ascii"))
