"""Sinh mxfp4.ptx: expert MXFP4 của gpt-oss.

Khối 17 byte: số mũ `e` rồi 32 số FP4, giá trị `v * 2^(e - 128)` với `v` là số nguyên -12..12 (gấp đôi FP4).
16 số đầu ở bốn bit thấp của 16 byte, 16 số sau ở bốn bit cao.

- `fp4_gemv`  `y = W x`, đọc thẳng khối, cộng FP32: lúc viết từng token;
- `fp4_half`  giải ra FP16 `[rows, width]`, cột thừa bằng 0: cho GEMM Tensor Core của lô;
- `fp4_rows`  gom các hàng `idx` của `x` thành `[m, width]`, cột thừa bằng 0;
- `fp4_glu`   `min(g, 7) * sigmoid(1.702 g) * (clamp(u, -7, 7) + 1)` sau khi cộng bias, ra `[m, width]`;
- `fp4_add`   `y[idx[t]] += w[t] * (d[t] + bias)`.

`idx` hay `w` bằng 0 nghĩa là hàng `t` và hệ số `pone`: dùng khi chỉ có một token.
"""

from ptx_text import fill, write

ROWS = 4  # số hàng mỗi warp của `fp4_gemv`
TABLE = 0xC8643210  # |v| của ba bit thấp, mỗi số bốn bit


def nibble(word, byte, high, out):
    """Số FP4 thứ `byte` (nửa cao hay thấp) của `word` thành f32 ở `out`."""
    at = 8 * byte + (4 if high else 0)
    pick = f"shl.b32 %k, {word}, 2;" if at == 0 else f"shr.u32 %k, {word}, {at - 2};"
    return [pick, "and.b32 %k, %k, 28;", "shr.u32 %k, %table, %k;", "and.b32 %k, %k, 15;",
            f"cvt.rn.f32.u32 {out}, %k;", f"shl.b32 %k, {word}, {28 - at};",
            "and.b32 %k, %k, -2147483648;", f"mov.b32 %bits, {out};", "xor.b32 %bits, %bits, %k;",
            f"mov.b32 {out}, %bits;"]


def block(addr):
    """Đọc khối 17 byte ở `addr` (không căn): `%n0..3` là 16 byte số, `%gain` là thang."""
    out = [f"and.b64 %at, {addr}, -4;", f"cvt.u32.u64 %sh, {addr};", "and.b32 %sh, %sh, 3;",
           "shl.b32 %sh, %sh, 3;"]
    out += [f"ld.global.nc.u32 %q{i}, [%at+{4 * i}];" for i in range(5)]
    out += ["shr.u32 %k, %q0, %sh;", "and.b32 %k, %k, 255;", "max.u32 %k, %k, 1;", "sub.u32 %k, %k, 1;",
            "shl.b32 %k, %k, 23;", "mov.b32 %gain, %k;", "add.u32 %sh, %sh, 8;"]
    return out + [f"shf.r.clamp.b32 %n{i}, %q{i}, %q{i + 1}, %sh;" for i in range(4)]


def text(lines):
    return "".join(f"    {line}\n" for line in lines)


REGS = """    .reg .u32 %q<5>, %n<4>, %k, %sh, %table, %bits;
    .reg .f32 %gain, %v;
    .reg .u64 %at;
    mov.u32 %table, <table>;
"""

GEMV = """
.visible .entry fp4_gemv(
    .param .u64 pw, .param .u64 px, .param .u64 py, .param .u32 pcols
)
{
<regs>
    .reg .pred %p;
    .reg .f32 %x<32>, %acc<4>, %sum, %other;
    .reg .u32 %lane, %row, %blocks, %b, %i;
    .reg .u64 %w, %xp, %y, %stride, %cell, %off, %xa;
    ld.param.u64 %w, [pw];
    ld.param.u64 %xp, [px];
    ld.param.u64 %y, [py];
    ld.param.u32 %blocks, [pcols];
    shr.u32 %blocks, %blocks, 5;
    mov.u32 %i, %tid.x;
    and.b32 %lane, %i, 31;
    shr.u32 %row, %i, 5;
    mov.u32 %i, %ctaid.x;
    mad.lo.u32 %row, %i, 4, %row;
    shl.b32 %row, %row, 2;
    mul.wide.u32 %stride, %blocks, 17;
    cvt.u64.u32 %off, %row;
    mad.lo.u64 %w, %stride, %off, %w;
    mov.f32 %acc0, 0f00000000;
    mov.f32 %acc1, 0f00000000;
    mov.f32 %acc2, 0f00000000;
    mov.f32 %acc3, 0f00000000;
    mov.u32 %b, %lane;
GEMV_LOOP:
    setp.ge.u32 %p, %b, %blocks;
    @%p bra GEMV_DONE;
    mul.wide.u32 %xa, %b, 128;
    add.u64 %xa, %xp, %xa;
<loads>
    mul.wide.u32 %cell, %b, 17;
    add.u64 %cell, %w, %cell;
<body>
    add.u32 %b, %b, 32;
    bra GEMV_LOOP;
GEMV_DONE:
@sum down %acc0 %other
@sum down %acc1 %other
@sum down %acc2 %other
@sum down %acc3 %other
    setp.ne.u32 %p, %lane, 0;
    @%p bra GEMV_END;
    mul.wide.u32 %off, %row, 4;
    add.u64 %y, %y, %off;
    st.global.f32 [%y], %acc0;
    st.global.f32 [%y+4], %acc1;
    st.global.f32 [%y+8], %acc2;
    st.global.f32 [%y+12], %acc3;
GEMV_END:
    ret;
}
"""

HALF = """
.visible .entry fp4_half(
    .param .u64 pw, .param .u64 pout, .param .u32 pcols, .param .u32 pwidth, .param .u32 prows
)
{
<regs>
    .reg .pred %p;
    .reg .f16 %h;
    .reg .u32 %t, %row, %b, %blocks, %span, %i;
    .reg .u64 %w, %out, %cell, %off;
    ld.param.u64 %w, [pw];
    ld.param.u64 %out, [pout];
    ld.param.u32 %blocks, [pcols];
    ld.param.u32 %span, [pwidth];
    shr.u32 %blocks, %blocks, 5;
    shr.u32 %span, %span, 5;
    mov.u32 %t, %tid.x;
    mov.u32 %i, %ctaid.x;
    mad.lo.u32 %t, %i, 128, %t;
    div.u32 %row, %t, %span;
    mul.lo.u32 %i, %row, %span;
    sub.u32 %b, %t, %i;
    ld.param.u32 %i, [prows];
    setp.ge.u32 %p, %row, %i;
    @%p bra HALF_END;
    mul.wide.u32 %off, %t, 64;
    add.u64 %out, %out, %off;
    setp.ge.u32 %p, %b, %blocks;
    @%p bra HALF_ZERO;
    mad.lo.u32 %i, %row, %blocks, %b;
    mul.wide.u32 %cell, %i, 17;
    add.u64 %cell, %w, %cell;
<body>
    ret;
HALF_ZERO:
    mov.u32 %i, 0;
<zeros>
HALF_END:
    ret;
}
"""

# Ba kernel theo hàng: luồng `c` của block 128 giữ các cột `c + 128 i` của hàng `ctaid`.
WALK = """
.visible .entry <name>(
<params>
)
{
    .reg .pred %p, %in, %has;
    .reg .f32 %a, %b, %c, %d, %one;
    .reg .u32 %t, %col, %cols, %width, %row;
    .reg .u64 %off, %ptr<8>, %at;
    mov.u32 %t, %ctaid.x;
    mov.u32 %col, %tid.x;
    mov.f32 %one, 0f3f800000;
<setup>
<name>_loop:
    setp.ge.u32 %p, %col, %width;
    @%p bra <name>_end;
    setp.lt.u32 %in, %col, %cols;
    mul.wide.u32 %off, %col, 4;
<step>
    add.u32 %col, %col, 128;
    bra <name>_loop;
<name>_end:
    ret;
}
"""


def params(names):
    kinds = {"p": "u64", "n": "u32", "f": "f32"}
    return ",\n".join(f"    .param .{kinds[name[0]]} {name}" for name in names) + "\n"


def row_of(ptr, idx):
    """`%row`: hàng `idx[t]`, hoặc `t` khi không có `idx`."""
    return ["mov.u32 %row, %t;", f"setp.ne.u64 %has, {idx}, 0;", "mul.wide.u32 %off, %t, 4;",
            f"add.u64 %at, {idx}, %off;", "@%has ld.global.u32 %row, [%at];"]


def shift(ptr, row, width):
    return [f"mul.wide.u32 %off, {row}, {width};", "shl.b64 %off, %off, 2;", f"add.u64 {ptr}, {ptr}, %off;"]


def walk(name, names, setup, step):
    return fill(WALK, name=name, params=params(names), setup=text(setup), step=text(step))


def at(ptr):
    return f"add.u64 %at, {ptr}, %off;"


def main():
    regs = fill(REGS.replace("%q<5>", "%q0, %q1, %q2, %q3, %q4").replace("%n<4>", "%n0, %n1, %n2, %n3"),
                table=str(TABLE - (1 << 32)))
    order = [(i % 16, i >= 16) for i in range(32)]

    loads = [f"ld.global.nc.f32 %x{i}, [%xa+{4 * i}];" for i in range(32)]
    body = []
    for r in range(ROWS):
        body += block("%cell") + ["mov.f32 %sum, 0f00000000;"]
        for i, (byte, high) in enumerate(order):
            body += nibble(f"%n{byte // 4}", byte % 4, high, "%v") + [f"fma.rn.f32 %sum, %v, %x{i}, %sum;"]
        body += [f"fma.rn.f32 %acc{r}, %sum, %gain, %acc{r};", "add.u64 %cell, %cell, %stride;"]
    out = fill(GEMV.replace("%x<32>", ", ".join(f"%x{i}" for i in range(32)))
               .replace("%acc<4>", "%acc0, %acc1, %acc2, %acc3"), regs=regs, loads=text(loads), body=text(body))

    body = block("%cell")
    for i, (byte, high) in enumerate(order):
        body += nibble(f"%n{byte // 4}", byte % 4, high, "%v")
        body += ["mul.rn.f32 %v, %v, %gain;", "cvt.rn.f16.f32 %h, %v;", f"st.global.b16 [%out+{2 * i}], %h;"]
    zeros = [f"st.global.u32 [%out+{4 * i}], %i;" for i in range(16)]
    out += fill(HALF, regs=regs, body=text(body), zeros=text(zeros))

    size = ["ld.param.u32 %cols, [ncols];", "ld.param.u32 %width, [nwidth];"]
    load = lambda reg, name: f"ld.param.u64 {reg}, [{name}];"
    rows = [load("%ptr0", "px"), load("%ptr1", "pidx"), load("%ptr2", "pout")] + size
    rows += row_of("%ptr0", "%ptr1") + shift("%ptr0", "%row", "%cols") + shift("%ptr2", "%t", "%width")
    step = ["mov.f32 %a, 0f00000000;", at("%ptr0"), "@%in ld.global.f32 %a, [%at];", at("%ptr2"),
            "st.global.f32 [%at], %a;"]
    out += walk("fp4_rows", ["px", "pidx", "pout", "ncols", "nwidth"], rows, step)

    glu = [load(f"%ptr{i}", name) for i, name in enumerate(["pg", "pu", "pbg", "pbu", "pout"])] + size
    glu += shift("%ptr0", "%t", "%cols") + shift("%ptr1", "%t", "%cols") + shift("%ptr4", "%t", "%width")
    step = ["mov.f32 %a, 0f00000000;", "@!%in bra glu_store;"]
    for reg, value, bias in (("%a", "%ptr0", "%ptr2"), ("%b", "%ptr1", "%ptr3")):
        step += [at(value), f"ld.global.f32 {reg}, [%at];", at(bias), "ld.global.nc.f32 %c, [%at];",
                 f"add.rn.f32 {reg}, {reg}, %c;"]
    # sigmoid(1.702 a) = 1 / (1 + 2^(-1.702 log2(e) a)).
    step += ["min.f32 %a, %a, 0f40e00000;", "min.f32 %b, %b, 0f40e00000;", "max.f32 %b, %b, 0fc0e00000;",
             "add.rn.f32 %b, %b, %one;", "mul.rn.f32 %c, %a, 0fc01d265f;", "ex2.approx.f32 %c, %c;",
             "add.rn.f32 %c, %c, %one;", "mul.rn.f32 %a, %a, %b;", "div.rn.f32 %a, %a, %c;", "glu_store:",
             at("%ptr4"), "st.global.f32 [%at], %a;"]
    out += walk("fp4_glu", ["pg", "pu", "pbg", "pbu", "pout", "ncols", "nwidth"], glu, step)

    add = [load(f"%ptr{i}", name) for i, name in enumerate(["pd", "pbias", "pidx", "pw", "py"])] + size
    add += ["ld.param.f32 %d, [fone];"] + row_of("%ptr4", "%ptr2")
    add += ["mul.wide.u32 %off, %t, 4;", "add.u64 %at, %ptr3, %off;", "@%has ld.global.f32 %d, [%at];"]
    add += shift("%ptr0", "%t", "%cols") + shift("%ptr4", "%row", "%cols")
    step = [at("%ptr0"), "ld.global.f32 %a, [%at];", at("%ptr1"), "ld.global.nc.f32 %b, [%at];",
            "add.rn.f32 %a, %a, %b;", at("%ptr4"), "ld.global.f32 %b, [%at];", "fma.rn.f32 %b, %a, %d, %b;",
            "st.global.f32 [%at], %b;"]
    out += walk("fp4_add", ["pd", "pbias", "pidx", "pw", "py", "ncols", "nwidth", "fone"], add, step)
    write("mxfp4.ptx", "// Generated by gen_mxfp4.py. Do not edit by hand.\n" + out)


if __name__ == "__main__":
    main()
