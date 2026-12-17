"""R11: sinh moe_group.ptx từ các kernel Bước B trong gemv.ptx.

Ba kernel gộp tối đa ba expert nóng của một lớp vào một launch:
  mma_deq_grp   từ `dequant`  : grid (4096, số ma trận), chọn nguồn và kiểu theo ctaid.y.
  mma_gath_grp  từ `mma_gath` : grid (tổng hàng padded), chọn expert theo ranh giới hàng.
  mma_gu_grp    từ `mma_gu`   : grid (N/128, tổng hàng padded/16), chọn Wg/Wu theo ranh giới tile.

Phần số học (giải lượng tử, cvt sang f16, mma.sync, SiLU, làm tròn f16) chép nguyên văn; script chỉ
thay header và phần nạp tham số. Mỗi mẫu thay phải khớp đúng một lần, không thì dừng. Đọc gemv.ptx
theo LF, ghi ASCII LF. Chạy: python gen_moe_group.py (trong thư mục gpu).
"""

import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "gemv.ptx"
OUT = HERE / "moe_group.ptx"


def entry(text: str, name: str) -> str:
    head = f".visible .entry {name}(\n"
    assert text.count(head) == 1, f"không thấy đúng một kernel {name}"
    start = text.index(head)
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def sub(body: str, old: str, new: str) -> str:
    assert body.count(old) == 1, f"mẫu không khớp đúng một lần:\n{old}"
    return body.replace(old, new)


def arith(body: str) -> list[str]:
    """Các lệnh số học (bỏ nạp tham số và tính địa chỉ) để so kernel gốc với kernel gộp."""
    keep = (
        "mma.", "cvt.rn", "cvt.f32", "fma.", "mul.f32", "add.f32", "sub.f32", "div.", "ex2.",
        "neg.f32", "ld.global", "st.global", "@%pv ld.global",
    )
    return [ln.strip() for ln in body.splitlines() if ln.strip().startswith(keep)]


def deq(text: str) -> str:
    src = entry(text, "dequant")
    k = sub(
        src,
        ".visible .entry dequant(\n"
        "    .param .u64 psrc,\n"
        "    .param .u64 pdst,\n"
        "    .param .u32 pkind\n"
        ")\n",
        ".visible .entry mma_deq_grp(\n"
        "    .param .u64 pdst,\n"
        "    .param .u64 pmstride,\n"
        + "".join(f"    .param .u64 ps{i},\n" for i in range(6))
        + "    .param .u32 pkinds\n"
        ")\n",
    )
    k = sub(
        k,
        "    .reg .u64 %src, %dst, %bid, %base, %addr, %out, %stride, %tx64;\n",
        "    .reg .u64 %src, %dst, %bid, %base, %addr, %out, %stride, %tx64;\n"
        "    .reg .u64 %gs<6>, %mstride, %y64;\n"
        "    .reg .u32 %ty, %kinds;\n"
        "    .reg .pred %py<6>;\n",
    )
    pick = "".join(f"    ld.param.u64 %gs{i}, [ps{i}];\n" for i in range(6))
    pick += (
        "    ld.param.u64 %dst, [pdst];\n"
        "    ld.param.u64 %mstride, [pmstride];\n"
        "    ld.param.u32 %kinds, [pkinds];\n"
        "    mov.u32 %ty, %ctaid.y;\n"
        "    mov.u64 %src, %gs0;\n"
    )
    for i in range(1, 6):
        pick += f"    setp.eq.u32 %py{i}, %ty, {i};\n    @%py{i} mov.u64 %src, %gs{i};\n"
    pick += (
        "    cvt.u64.u32 %y64, %ty;\n"
        "    mul.lo.u64 %y64, %y64, %mstride;\n"
        "    add.u64 %dst, %dst, %y64;\n"
        "    shr.u32 %kind, %kinds, %ty;\n"
        "    and.b32 %kind, %kind, 1;\n"
    )
    k = sub(
        k,
        "    ld.param.u64 %src, [psrc];\n"
        "    ld.param.u64 %dst, [pdst];\n"
        "    ld.param.u32 %kind, [pkind];\n",
        pick,
    )
    assert arith(k) == arith(src)
    return k


def gath(text: str) -> str:
    src = entry(text, "mma_gath")
    k = sub(
        src,
        ".visible .entry mma_gath(\n"
        "    .param .u64 px,\n"
        "    .param .u64 pidx,\n"
        "    .param .u64 pout,\n"
        "    .param .u32 pm,\n"
        "    .param .u32 phid\n"
        ")\n",
        ".visible .entry mma_gath_grp(\n"
        "    .param .u64 px,\n"
        "    .param .u64 pidx,\n"
        "    .param .u64 pout,\n"
        "    .param .u32 phid,\n"
        + "".join(f"    .param .u32 pm{i},\n" for i in range(3))
        + "".join(f"    .param .u32 pia{i},\n" for i in range(3))
        + "    .param .u32 prb1,\n"
        "    .param .u32 prb2\n"
        ")\n",
    )
    k = sub(
        k,
        "    .reg .u32 %r, %m, %hid, %c, %tok;\n",
        "    .reg .u32 %r, %m, %hid, %c, %tok;\n"
        "    .reg .u32 %m<3>, %ia<3>, %ia, %rb1, %rb2, %lr;\n"
        "    .reg .pred %pj1, %pj2;\n",
    )
    # Hàng r của cả nhóm thuộc expert j khi rb_j <= r < rb_{j+1}; `lr` là hàng trong expert.
    # Đường cũ: pv = r < m, đọc idx[r]. Ở đây: pv = lr < m_j, đọc idx[ia_j + lr]. Đích vẫn theo r.
    pick = (
        "    ld.param.u64 %x, [px];\n"
        "    ld.param.u64 %idx, [pidx];\n"
        "    ld.param.u64 %out, [pout];\n"
        "    ld.param.u32 %hid, [phid];\n"
        + "".join(f"    ld.param.u32 %m{i}, [pm{i}];\n" for i in range(3))
        + "".join(f"    ld.param.u32 %ia{i}, [pia{i}];\n" for i in range(3))
        + "    ld.param.u32 %rb1, [prb1];\n"
        "    ld.param.u32 %rb2, [prb2];\n"
        "    mov.u32 %r, %ctaid.x;\n"
        "    setp.ge.u32 %pj1, %r, %rb1;\n"
        "    setp.ge.u32 %pj2, %r, %rb2;\n"
        "    mov.u32 %m, %m0;\n"
        "    mov.u32 %ia, %ia0;\n"
        "    mov.u32 %lr, %r;\n"
        "    @%pj1 mov.u32 %m, %m1;\n"
        "    @%pj1 mov.u32 %ia, %ia1;\n"
        "    @%pj1 sub.u32 %lr, %r, %rb1;\n"
        "    @%pj2 mov.u32 %m, %m2;\n"
        "    @%pj2 mov.u32 %ia, %ia2;\n"
        "    @%pj2 sub.u32 %lr, %r, %rb2;\n"
        "    setp.lt.u32 %pv, %lr, %m;\n"
        "    mov.u32 %tok, 0;\n"
        "    add.u32 %lr, %lr, %ia;\n"
        "    mul.wide.u32 %a, %lr, 4;\n"
        "    add.u64 %a, %idx, %a;\n"
    )
    k = sub(
        k,
        "    ld.param.u64 %x, [px];\n"
        "    ld.param.u64 %idx, [pidx];\n"
        "    ld.param.u64 %out, [pout];\n"
        "    ld.param.u32 %m, [pm];\n"
        "    ld.param.u32 %hid, [phid];\n"
        "    mov.u32 %r, %ctaid.x;\n"
        "    setp.lt.u32 %pv, %r, %m;\n"
        "    mov.u32 %tok, 0;\n"
        "    mul.wide.u32 %a, %r, 4;\n"
        "    add.u64 %a, %idx, %a;\n",
        pick,
    )
    k = k.replace("mg_loop", "mgg_loop").replace("mg_done", "mgg_done")
    assert arith(k) == arith(src)
    return k


def gu(text: str) -> str:
    src = entry(text, "mma_gu")
    k = sub(
        src,
        "    .param .u64 pg,\n    .param .u64 pu,\n",
        "".join(f"    .param .u64 pg{i},\n    .param .u64 pu{i},\n" for i in range(3)),
    )
    k = sub(k, ".visible .entry mma_gu(\n", ".visible .entry mma_gu_grp(\n")
    k = sub(
        k,
        "    .param .u32 pn\n)\n",
        "    .param .u32 pn,\n    .param .u32 pt1,\n    .param .u32 pt2\n)\n",
    )
    k = sub(
        k,
        "    .reg .pred %pk;\n",
        "    .reg .pred %pk, %pj1, %pj2;\n"
        "    .reg .u64 %gs<3>, %us<3>;\n"
        "    .reg .u32 %ty, %tb1, %tb2;\n",
    )
    # Tile hàng y (16 hàng) thuộc expert j khi tb_j <= y < tb_{j+1}. Hàng của A và H vẫn theo y
    # của cả nhóm, như đường cũ theo y của một expert.
    pick = "".join(
        f"    ld.param.u64 %gs{i}, [pg{i}];\n    ld.param.u64 %us{i}, [pu{i}];\n" for i in range(3)
    ) + (
        "    ld.param.u32 %tb1, [pt1];\n"
        "    ld.param.u32 %tb2, [pt2];\n"
        "    mov.u32 %ty, %ctaid.y;\n"
        "    setp.ge.u32 %pj1, %ty, %tb1;\n"
        "    setp.ge.u32 %pj2, %ty, %tb2;\n"
        "    mov.u64 %G, %gs0;\n"
        "    mov.u64 %U, %us0;\n"
        "    @%pj1 mov.u64 %G, %gs1;\n"
        "    @%pj1 mov.u64 %U, %us1;\n"
        "    @%pj2 mov.u64 %G, %gs2;\n"
        "    @%pj2 mov.u64 %U, %us2;\n"
    )
    k = sub(k, "    ld.param.u64 %G, [pg];\n    ld.param.u64 %U, [pu];\n", pick)
    labels = set(re.findall(r"^([A-Za-z_][A-Za-z0-9_]*):", k, re.M))
    for lab in sorted(labels, key=len, reverse=True):
        k = re.sub(rf"\b{lab}\b", f"g{lab}", k)
    assert arith(k) == arith(src)
    return k


def main() -> None:
    text = SRC.read_bytes().decode("ascii").replace("\r\n", "\n")
    parts = [
        "// R11: generated by gen_moe_group.py from gemv.ptx. Do not edit by hand.",
        "// Arithmetic is copied verbatim from the source kernels; only expert selection differs.",
        deq(text),
        gath(text),
        gu(text),
    ]
    body = "\n".join(parts)
    body.encode("ascii")
    OUT.write_bytes(body.encode("ascii"))
    print(f"ghi {OUT.name}: {len(body)} byte")


if __name__ == "__main__":
    main()
