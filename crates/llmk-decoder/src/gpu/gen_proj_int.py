"""Sinh proj_int.ptx: nhân ma trận bằng số nguyên 8 bit cho lượt đọc prompt của model FFN thường.

Mỗi hàng của đầu vào và trọng số chia thành đoạn `CHUNK` giá trị, mỗi đoạn một hệ số `max / 127`. Giá trị
ngoại lai chỉ làm thô đoạn chứa nó. Tích trong đoạn cộng bằng int32, hết đoạn thì nhân hai hệ số rồi cộng FP32.

- `int_rows`: f32 `[m, stride]` ra int8 `[m, k]` và hệ số `[k / CHUNK, rows]`.
- `int_mat`: như trên cho trọng số f16 `[n, k]`.
- `int_swiglu`: `silu(g) * u` của hai bảng f32 ra thẳng int8, khỏi ghi rồi đọc lại tích dạng f32.
- `int_proj_t64`: `y = x w^T`. Khung nạp dữ liệu lấy từ `gen_proj_tile.py`: mảnh int8 của
  `m16n8k32` nằm đúng byte như mảnh f16 của `m16n8k16`, nên một chặng 64 byte là một đoạn.

    python -B gen_proj_int.py
"""

import re

import gen_proj_tile as tile
from ptx_text import fill, write

CHUNK = 64
BAND = 8

# Một warp một đoạn, mỗi luồng hai giá trị liền nhau. Một khối làm lần lượt `BAND` hàng để
# card phát ít khối hơn.
QUANT = """
.visible .entry <name>(
    .param .u64 px, .param .u64 pq, .param .u64 ps, .param .u32 pstride, .param .u32 pk, .param .u32 prows,
    .param .u32 pcount
?gate|    , .param .u64 pu
)
{
    .reg .f32 %a, %b, %m, %t, %inv;
    .reg .b16 %ha, %hb;
    .reg .s32 %ia, %ib;
    .reg .u32 %tx, %lane, %warp, %row, %last, %col, %u, %k, %stride, %rows;
    .reg .u64 %x, %q, %s, %off, %kstep, %xstep;
    .reg .pred %p, %first;
?gate|    .reg .f32 %ua, %ub;
?gate|    .reg .u64 %up;
    mov.u32 %tx, %tid.x;
    and.b32 %lane, %tx, 31;
    setp.eq.u32 %first, %lane, 0;
    shr.u32 %warp, %tx, 5;
    mov.u32 %u, %ctaid.x;
    mov.u32 %row, %ctaid.y;
    mul.lo.u32 %row, %row, <band>;
    ld.param.u32 %last, [pcount];
    add.u32 %u, %row, <band>;
    min.u32 %last, %last, %u;
    mov.u32 %u, %ctaid.x;
    ld.param.u32 %stride, [pstride];
    ld.param.u32 %k, [pk];
    ld.param.u32 %rows, [prows];
    mad.lo.u32 %warp, %u, 4, %warp;
    shl.b32 %col, %warp, 5;
    add.u32 %col, %col, %lane;
    shl.b32 %col, %col, 1;
    ld.param.u64 %x, [px];
    mul.wide.u32 %off, %row, %stride;
    add.u64 %x, %x, %off;
    mul.wide.u32 %off, %col, <size>;
    add.u64 %x, %x, %off;
?gate|    ld.param.u64 %s, [px];
?gate|    sub.u64 %up, %x, %s;
?gate|    ld.param.u64 %s, [pu];
?gate|    add.u64 %up, %up, %s;
    ld.param.u64 %s, [ps];
    mad.lo.u32 %u, %warp, %rows, %row;
    mul.wide.u32 %off, %u, 4;
    add.u64 %s, %s, %off;
    ld.param.u64 %q, [pq];
    mul.wide.u32 %off, %row, %k;
    add.u64 %q, %q, %off;
    cvt.u64.u32 %off, %col;
    add.u64 %q, %q, %off;
    cvt.u64.u32 %kstep, %k;
    cvt.u64.u32 %xstep, %stride;
IQ_ROW:
?!half|    ld.global.v2.f32 {%a, %b}, [%x];
?half|    ld.global.v2.b16 {%ha, %hb}, [%x];
?half|    cvt.f32.f16 %a, %ha;
?half|    cvt.f32.f16 %b, %hb;
?gate|    ld.global.v2.f32 {%ua, %ub}, [%up];
<silu>    abs.f32 %m, %a;
    abs.f32 %t, %b;
    max.f32 %m, %m, %t;
@max bfly %m %t
    mul.f32 %m, %m, 0f3c010204;
    @%first st.global.f32 [%s], %m;
    setp.gt.f32 %p, %m, 0f00000000;
    mov.f32 %inv, 0f00000000;
    @%p rcp.approx.ftz.f32 %inv, %m;
    mul.f32 %a, %a, %inv;
    mul.f32 %b, %b, %inv;
    cvt.rni.s32.f32 %ia, %a;
    cvt.rni.s32.f32 %ib, %b;
    st.global.v2.b8 [%q], {%ia, %ib};
    add.u64 %x, %x, %xstep;
?gate|    add.u64 %up, %up, %xstep;
    add.u64 %q, %q, %kstep;
    add.u64 %s, %s, 4;
    add.u32 %row, %row, 1;
    setp.lt.u32 %p, %row, %last;
    @%p bra IQ_ROW;
    ret;
}
"""


def silu(reg, up):
    """`reg = reg / (1 + exp(-reg)) * up`, như kernel `swiglu`, chia xấp xỉ: `div.rn` chậm gấp đôi cả kernel."""
    return f"""?gate|    mul.f32 %m, {reg}, 0fbfb8aa3b;
?gate|    ex2.approx.ftz.f32 %m, %m;
?gate|    add.f32 %m, %m, 0f3f800000;
?gate|    rcp.approx.ftz.f32 %m, %m;
?gate|    mul.f32 {reg}, {reg}, %m;
?gate|    mul.f32 {reg}, {reg}, {up};
"""


QUANT = QUANT.replace("<silu>", silu("%a", "%ua") + silu("%b", "%ub"))

FLOAT_MMA = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
INT_MMA = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"


def proj(name, bm, bn, wm, wn):
    """Kernel FP16 `[bm, bn]` của `gen_proj_tile` đổi sang int8, `pk` tính theo cặp byte."""
    text = tile.gen_kernel(name, bm, bn, wm, wn, 3, "plain")
    mh, nw = wm // 16, wn // 8
    seen = set()

    def swap(match):
        regs = match[1].replace("%v", "%q")
        start = regs if regs in seen else "{%zero,%zero,%zero,%zero}"
        seen.add(regs)
        return f"{INT_MMA} {regs},{match[2]},{start};"

    text = re.sub(re.escape(FLOAT_MMA) + r" (\{[^}]*\}),(\{[^}]*\},\{[^}]*\}),\{[^}]*\};", swap, text)
    assert len(seen) == mh * nw and FLOAT_MMA not in text
    # Hệ số của đoạn đang xong: hàng `r_out + 8 i`, cột `c_out + 8 j`, `+ 1`.
    fold = [f"ld.global.f32 %sr{i}, [%sxp+{32 * i}];" for i in range(2 * mh)]
    fold += [f"ld.global.v2.f32 {{%sc{2 * j}, %sc{2 * j + 1}}}, [%swp+{32 * j}];" for j in range(nw)]
    for mi in range(mh):
        for nj in range(nw):
            for i in range(4):
                v = 4 * (mi * nw + nj) + i
                fold.append(f"cvt.rn.f32.s32 %ft, %q{v};")
                fold.append(f"mul.f32 %fs, %sr{2 * mi + i // 2}, %sc{2 * nj + i % 2};")
                fold.append(f"fma.rn.f32 %v{v}, %ft, %fs, %v{v};")
    fold += ["add.u64 %sxp, %sxp, %sxstep;", "add.u64 %swp, %swp, %swstep;"]
    fold = "".join(f"    {line}\n" for line in fold)
    end = "    setp.eq.u32 %pwrap, %rd_s, 2;\n"
    assert text.count(end) == 1
    text = text.replace(end, fold + end)
    # Con trỏ hệ số, dựng trước khi nạp chặng đầu.
    setup = f"""    mov.s32 %zero, 0;
    ld.param.u64 %sxp, [psx];
    ld.param.u64 %swp, [psw];
    shr.u32 %g, %lane, 2;
    mad.lo.u32 %tmp, %wm_id, {wm}, %r_cta;
    add.u32 %tmp, %tmp, %g;
    mul.wide.u32 %off, %tmp, 4;
    add.u64 %sxp, %sxp, %off;
    and.b32 %p, %lane, 3;
    shl.b32 %p, %p, 1;
    mad.lo.u32 %tmp, %wn_id, {wn}, %c_cta;
    add.u32 %tmp, %tmp, %p;
    mul.wide.u32 %off, %tmp, 4;
    add.u64 %swp, %swp, %off;
    ld.param.u32 %tmp, [pmpad];
    mul.wide.u32 %sxstep, %tmp, 4;
    mul.wide.u32 %swstep, %n, 4;
"""
    mark = "    shr.u32 %k_steps, %klen, 5;\n"
    assert text.count(mark) == 1
    text = text.replace(mark, setup + mark)
    text = text.replace(".param .u32 pk)\n{\n", f""".param .u32 pk,
    .param .u64 psx, .param .u64 psw, .param .u32 pmpad)
{{
    .reg .s32 %zero, %q<{4 * mh * nw}>;
    .reg .f32 %ft, %fs, %sr<{2 * mh}>, %sc<{2 * nw}>;
    .reg .u64 %sxp, %swp, %sxstep, %swstep;
""")
    return text


def main():
    head = "// Generated by gen_proj_int.py. Do not edit by hand.\n"
    kinds = [("int_rows", "4", False), ("int_mat", "2", False), ("int_swiglu", "4", True)]
    quant = "".join(fill(QUANT, name=n, half=size == "2", size=size, gate=gate, band=str(BAND)) for n, size, gate in kinds)
    write("proj_int.ptx", head + quant + proj("int_proj_t64", 64, 64, 32, 32))


if __name__ == "__main__":
    main()
