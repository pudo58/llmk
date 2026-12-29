"""Sinh hc_int.ptx: phép nhân của HC theo lô với trọng số Q4_K giữ nguyên số nguyên.

Q4_K là `w = s * q - m = s * (q - 8) + (8 s - m)`: `q` 4 bit, `s` và `m` riêng cho mỗi đoạn 32 giá trị. Đầu vào
của một hàng, trong một khúc K, thành số nguyên tới 2^22 nhân một lũy thừa của 2, tách ra ba chữ số 8 bit (chữ
số cao có dấu). Ba lệnh `mma` số nguyên cho tích đúng tuyệt đối của mỗi đoạn, `2^22 * 8 * 32 = 2^30` vừa int32,
rồi mới sang FP32:

    y = xs * sum_j (s_j * sum((q - 8) * x) + (8 s_j - m_j) * sum(x))

- `hq_mat`: Q4_K ra `q - 8` (byte, `[n, k]`) và cặp `(s, 8 s - m)` ở `[k / 32, n]`.
- `hq_rows`: f32 ra ba mặt chữ số `[rows, k]`, tổng từng đoạn `[k / 32, rows]`, hệ số `[splits, rows]`.
- `hq_proj`: phép nhân, chia K theo `ctaid.z` như `mma_proj_splitk`. CTA 64x64, warp 32x32.

    python -B gen_hc_int.py
"""

from ptx_text import write

SUB = 32  # số cột mỗi hệ số Q4_K, cũng là K của một lệnh mma
STAGES = 3
BM = BN = 64
PLANE = BM * SUB  # byte một mặt chữ số của một chặng
STAGE = 3 * PLANE + BN * SUB

MAT = """
.visible .entry hq_mat(
    .param .u64 psrc, .param .u64 pq, .param .u64 pw, .param .u32 pcols, .param .u32 prows
)
{
    .reg .pred %p, %hi;
    .reg .b16 %h;
    .reg .f32 %d, %dmin, %s, %m, %t;
    .reg .u32 %tx, %bid, %b0, %b1, %b2, %j, %u, %row, %col, %cols, %rows;
    .reg .u64 %src, %q, %w, %a;
    ld.param.u64 %src, [psrc];
    ld.param.u64 %q, [pq];
    ld.param.u64 %w, [pw];
    ld.param.u32 %cols, [pcols];
    ld.param.u32 %rows, [prows];
    mov.u32 %tx, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mul.wide.u32 %a, %bid, 144;
    add.u64 %src, %src, %a;
    // Nibble: nhom 64 gia tri dung chung 32 byte, 32 gia tri dau o nua thap.
    shr.u32 %u, %tx, 6;
    shl.b32 %u, %u, 5;
    and.b32 %b0, %tx, 31;
    add.u32 %u, %u, %b0;
    cvt.u64.u32 %a, %u;
    add.u64 %a, %src, %a;
    ld.global.u8 %b0, [%a+16];
    and.b32 %u, %tx, 32;
    setp.ne.u32 %hi, %u, 0;
    and.b32 %b1, %b0, 15;
    shr.u32 %b0, %b0, 4;
    selp.b32 %b0, %b0, %b1, %hi;
    mul.wide.u32 %a, %bid, 256;
    add.u64 %q, %q, %a;
    cvt.u64.u32 %a, %tx;
    add.u64 %q, %q, %a;
    sub.u32 %b0, %b0, 8;
    st.global.u8 [%q], %b0;
    setp.ge.u32 %p, %tx, 8;
    @%p ret;
    // Luong 0..7: he so cua doan j.
    ld.global.b16 %h, [%src];
    cvt.f32.f16 %d, %h;
    ld.global.b16 %h, [%src+2];
    cvt.f32.f16 %dmin, %h;
    cvt.u64.u32 %a, %tx;
    add.u64 %a, %src, %a;
    setp.ge.u32 %hi, %tx, 4;
    @%hi bra HM_HIGH;
    ld.global.u8 %b0, [%a+4];
    ld.global.u8 %b1, [%a+8];
    and.b32 %b0, %b0, 63;
    and.b32 %b1, %b1, 63;
    bra HM_PUT;
HM_HIGH:
    ld.global.u8 %u, [%a+8];
    ld.global.u8 %b2, [%a];
    ld.global.u8 %b1, [%a+4];
    and.b32 %b0, %u, 15;
    shr.u32 %b2, %b2, 6;
    shl.b32 %b2, %b2, 4;
    or.b32 %b0, %b0, %b2;
    shr.u32 %u, %u, 4;
    shr.u32 %b1, %b1, 6;
    shl.b32 %b1, %b1, 4;
    or.b32 %b1, %u, %b1;
HM_PUT:
    cvt.rn.f32.u32 %t, %b0;
    mul.f32 %s, %d, %t;
    cvt.rn.f32.u32 %t, %b1;
    mul.f32 %m, %dmin, %t;
    neg.f32 %m, %m;
    fma.rn.f32 %m, %s, 0f41000000, %m;
    shr.u32 %cols, %cols, 8;
    div.u32 %row, %bid, %cols;
    mul.lo.u32 %u, %row, %cols;
    sub.u32 %col, %bid, %u;
    shl.b32 %col, %col, 3;
    add.u32 %col, %col, %tx;
    mad.lo.u32 %u, %col, %rows, %row;
    mul.wide.u32 %a, %u, 8;
    add.u64 %w, %w, %a;
    st.global.v2.f32 [%w], {%s, %m};
    ret;
}
"""

ROWS = """
.visible .entry hq_rows(
    .param .u64 px, .param .u64 pq, .param .u64 psum, .param .u64 pxs, .param .u32 pstride, .param .u32 pk,
    .param .u32 pseg, .param .u32 prows
)
{
    .shared .align 4 .b8 hq_top[16];
    .reg .pred %p, %first;
    .reg .f32 %a, %b, %m, %t, %inv, %xs;
    .reg .s32 %ia, %ib, %sum, %o, %da, %db;
    .reg .u32 %tx, %lane, %warp, %row, %seg, %k, %kseg, %rows, %stride, %u, %col, %at, %sm;
    .reg .u64 %x, %q, %qm, %ql, %s, %off, %plane, %sstep;
    ld.param.u32 %k, [pk];
    ld.param.u32 %kseg, [pseg];
    ld.param.u32 %rows, [prows];
    ld.param.u32 %stride, [pstride];
    mov.u32 %tx, %tid.x;
    and.b32 %lane, %tx, 31;
    shr.u32 %warp, %tx, 5;
    mov.u32 %seg, %ctaid.x;
    mov.u32 %row, %ctaid.y;
    // Moi luong hai gia tri lien nhau trong tung doan 256.
    mul.lo.u32 %col, %seg, %kseg;
    shl.b32 %u, %tx, 1;
    add.u32 %col, %col, %u;
    ld.param.u64 %x, [px];
    mul.wide.u32 %off, %row, %stride;
    cvt.u64.u32 %s, %col;
    add.u64 %off, %off, %s;
    shl.b64 %off, %off, 2;
    add.u64 %x, %x, %off;
    mov.f32 %m, 0f00000000;
    mov.u32 %at, 0;
    mov.u64 %off, %x;
HR_MAX:
    ld.global.v2.f32 {%a, %b}, [%off];
    abs.f32 %a, %a;
    abs.f32 %b, %b;
    max.f32 %m, %m, %a;
    max.f32 %m, %m, %b;
    add.u64 %off, %off, 1024;
    add.u32 %at, %at, 256;
    setp.lt.u32 %p, %at, %kseg;
    @%p bra HR_MAX;
<max>    setp.eq.u32 %first, %lane, 0;
    mov.u32 %sm, hq_top;
    shl.b32 %u, %warp, 2;
    add.u32 %u, %sm, %u;
    @%first st.shared.f32 [%u], %m;
    bar.sync 0;
    ld.shared.f32 %a, [%sm];
    ld.shared.f32 %b, [%sm+4];
    max.f32 %m, %a, %b;
    ld.shared.f32 %a, [%sm+8];
    ld.shared.f32 %b, [%sm+12];
    max.f32 %m, %m, %a;
    max.f32 %m, %m, %b;
    // He so la luy thua cua 2: |x| < 2p, x = xs * (so nguyen toi 2^22).
    and.b32 %u, %m, 0x7f800000;
    setp.eq.u32 %p, %u, 0;
    @%p mov.u32 %u, 0x3f800000;
    mov.b32 %t, %u;
    mul.f32 %xs, %t, 0f35000000;
    rcp.rn.f32 %inv, %xs;
    ld.param.u64 %s, [pxs];
    mad.lo.u32 %u, %seg, %rows, %row;
    mul.wide.u32 %off, %u, 4;
    add.u64 %s, %s, %off;
    setp.eq.u32 %p, %tx, 0;
    @%p st.global.f32 [%s], %xs;
    ld.param.u64 %q, [pq];
    mul.wide.u32 %plane, %rows, %k;
    mul.wide.u32 %off, %row, %k;
    add.u64 %q, %q, %off;
    cvt.u64.u32 %off, %col;
    add.u64 %q, %q, %off;
    // Tong moi doan 32 gia tri: 16 luong, luong dau ghi.
    and.b32 %u, %lane, 15;
    setp.eq.u32 %first, %u, 0;
    ld.param.u64 %s, [psum];
    shr.u32 %u, %col, 5;
    mad.lo.u32 %u, %u, %rows, %row;
    mul.wide.u32 %off, %u, 4;
    add.u64 %s, %s, %off;
    mul.wide.u32 %sstep, %rows, 32;
    mov.u32 %at, 0;
HR_PUT:
    ld.global.v2.f32 {%a, %b}, [%x];
    mul.f32 %a, %a, %inv;
    mul.f32 %b, %b, %inv;
    cvt.rni.s32.f32 %ia, %a;
    cvt.rni.s32.f32 %ib, %b;
    add.s32 %sum, %ia, %ib;
<sum>    cvt.rn.f32.s32 %t, %sum;
    @%first st.global.f32 [%s], %t;
    add.u64 %qm, %q, %plane;
    add.u64 %ql, %qm, %plane;
    st.global.v2.b8 [%ql], {%ia, %ib};
    shr.s32 %da, %ia, 8;
    shr.s32 %db, %ib, 8;
    st.global.v2.b8 [%qm], {%da, %db};
    shr.s32 %da, %ia, 16;
    shr.s32 %db, %ib, 16;
    st.global.v2.b8 [%q], {%da, %db};
    add.u64 %x, %x, 1024;
    add.u64 %q, %q, 256;
    add.u64 %s, %s, %sstep;
    add.u32 %at, %at, 256;
    setp.lt.u32 %p, %at, %kseg;
    @%p bra HR_PUT;
    ret;
}
"""


def bfly(op, reg, other, steps):
    return "".join(
        f"    shfl.sync.bfly.b32 {other}, {reg}, {s}, 31, -1;\n    {op} {reg}, {reg}, {other};\n" for s in steps
    )


ROWS = ROWS.replace("<max>", bfly("max.f32", "%m", "%t", (16, 8, 4, 2, 1)))
ROWS = ROWS.replace("<sum>", bfly("add.s32", "%sum", "%o", (8, 4, 2, 1)))


def quad(name, at):
    return "{" + ",".join(f"%{name}{i}" for i in range(at, at + 4)) + "}"


def proj():
    """Mỗi chặng là một đoạn 32 cột: ba mặt chữ số của 64 hàng `x`, rồi 64 hàng `q`."""
    total = STAGES * STAGE
    out = [
        "",
        ".visible .entry hq_proj(",
        "    .param .u64 px, .param .u64 psum, .param .u64 pxs, .param .u64 pq, .param .u64 pw, .param .u64 py,",
        "    .param .u32 pm, .param .u32 pn, .param .u32 pk, .param .u32 pseg)",
        "{",
        f"    .shared .align 128 .b8 hq_sm[{total}];",
        "    .reg .u64 %x, %q, %y, %sum, %sw, %off, %plane, %gd<3>, %gq, %sumstep, %swstep;",
        "    .reg .u32 %m, %n, %k, %kseg, %tx, %lane, %warp, %wm, %wn, %r0, %c0, %seg, %k0, %u, %t, %row;",
        "    .reg .u32 %wr, %rda, %rdb, %rs, %ws, %left, %load, %g, %p;",
        "    .reg .pred %more, %wrap, %ok;",
        "    .reg .b32 %a<24>, %b<8>;",
        "    .reg .s32 %q<4>;",
        "    .reg .f32 %v<32>, %s<16>, %z<4>, %f, %xs;",
    ]
    e = lambda line: out.append("    " + line)
    label = lambda name: out.append(name + ":")
    for reg, param in (("m", "pm"), ("n", "pn"), ("k", "pk"), ("kseg", "pseg")):
        e(f"ld.param.u32 %{reg}, [{param}];")
    e("mov.u32 %tx, %tid.x;")
    e("and.b32 %lane, %tx, 31;")
    e("shr.u32 %warp, %tx, 5;")
    e("and.b32 %wm, %warp, 1;")
    e("shr.u32 %wn, %warp, 1;")
    e("mov.u32 %r0, %ctaid.x;")
    e("shl.b32 %r0, %r0, 6;")
    e("mov.u32 %c0, %ctaid.y;")
    e("shl.b32 %c0, %c0, 6;")
    e("mov.u32 %seg, %ctaid.z;")
    e("mul.lo.u32 %k0, %seg, %kseg;")
    # Nạp: luồng tx chép 16 byte thứ tx & 1 của hàng tx >> 1. Xoay chỗ theo hàng để ldmatrix không đụng bank.
    e("shr.u32 %row, %tx, 1;")
    e("and.b32 %u, %tx, 1;")
    e("shl.b32 %t, %u, 4;")
    e("add.u32 %t, %t, %k0;")
    e("shr.u32 %g, %row, 2;")
    e("and.b32 %g, %g, 1;")
    e("xor.b32 %u, %u, %g;")
    e("shl.b32 %u, %u, 4;")
    e("shl.b32 %g, %row, 5;")
    e("add.u32 %u, %u, %g;")
    e("mov.u32 %wr, hq_sm;")
    e("add.u32 %wr, %wr, %u;")
    e("ld.param.u64 %x, [px];")
    e("ld.param.u64 %q, [pq];")
    e("mul.wide.u32 %plane, %m, %k;")
    for ptr, base, first, size in (("gd0", "x", "r0", "m"), ("gq", "q", "c0", "n")):
        e(f"add.u32 %u, %{first}, %row;")
        e(f"sub.u32 %g, %{size}, 1;")
        e("min.u32 %u, %u, %g;")
        e("mul.wide.u32 %off, %u, %k;")
        e(f"add.u64 %{ptr}, %{base}, %off;")
        e("cvt.u64.u32 %off, %t;")
        e(f"add.u64 %{ptr}, %{ptr}, %off;")
    e("add.u64 %gd1, %gd0, %plane;")
    e("add.u64 %gd2, %gd1, %plane;")
    # Đọc: 16 hàng một ldmatrix.x4, nửa thấp rồi nửa cao của 32 byte.
    e("and.b32 %u, %lane, 15;")
    e("shr.u32 %t, %lane, 4;")
    e("shr.u32 %g, %u, 2;")
    e("and.b32 %g, %g, 1;")
    e("xor.b32 %t, %t, %g;")
    e("shl.b32 %t, %t, 4;")
    e("shl.b32 %u, %u, 5;")
    e("add.u32 %t, %t, %u;")
    e("mov.u32 %g, hq_sm;")
    e("add.u32 %t, %t, %g;")
    e("mad.lo.u32 %rda, %wm, 1024, %t;")
    e(f"mad.lo.u32 %rdb, %wn, 1024, %t;")
    e(f"add.u32 %rdb, %rdb, {3 * PLANE};")
    # Hệ số: hàng `r0 + 32 wm + g + 8 i`, cột `c0 + 32 wn + 8 j + p`.
    e("shr.u32 %g, %lane, 2;")
    e("and.b32 %p, %lane, 3;")
    e("shl.b32 %p, %p, 1;")
    e("mad.lo.u32 %g, %wm, 32, %g;")
    e("add.u32 %g, %g, %r0;")
    e("mad.lo.u32 %p, %wn, 32, %p;")
    e("add.u32 %p, %p, %c0;")
    e("shr.u32 %k0, %k0, 5;")
    for ptr, param, size, at, step, wide in (("sum", "psum", "m", "g", "sumstep", 4), ("sw", "pw", "n", "p", "swstep", 8)):
        e(f"ld.param.u64 %{ptr}, [{param}];")
        e(f"mad.lo.u32 %u, %k0, %{size}, %{at};")
        e(f"mul.wide.u32 %off, %u, {wide};")
        e(f"add.u64 %{ptr}, %{ptr}, %off;")
        e(f"mul.wide.u32 %{step}, %{size}, {wide};")
    for i in range(32):
        e(f"mov.f32 %v{i}, 0f00000000;")
    e("shr.u32 %left, %kseg, 5;")
    e("mov.u32 %load, %left;")

    def fetch():
        for i in range(3):
            e(f"cp.async.cg.shared.global [%wr+{i * PLANE}], [%gd{i}], 16;")
            e(f"add.u64 %gd{i}, %gd{i}, 32;")
        e(f"cp.async.cg.shared.global [%wr+{3 * PLANE}], [%gq], 16;")
        e("add.u64 %gq, %gq, 32;")
        e("sub.u32 %load, %load, 1;")

    # Mỗi đoạn K dài ít nhất 256, nên hai chặng đầu luôn có.
    for _ in range(STAGES - 1):
        fetch()
        e("cp.async.commit_group;")
        e(f"add.u32 %wr, %wr, {STAGE};")
    e(f"mov.u32 %ws, {STAGES - 1};")
    e("mov.u32 %rs, 0;")
    label("HQ_LOOP")
    e(f"cp.async.wait_group {STAGES - 2};")
    e("bar.sync 0;")
    e("setp.ne.u32 %more, %load, 0;")
    e("@!%more bra HQ_FULL;")
    fetch()
    label("HQ_FULL")
    e("cp.async.commit_group;")
    e("add.u32 %ws, %ws, 1;")
    e(f"add.u32 %wr, %wr, {STAGE};")
    e(f"setp.eq.u32 %wrap, %ws, {STAGES};")
    e("@%wrap mov.u32 %ws, 0;")
    e(f"@%wrap sub.u32 %wr, %wr, {total};")
    for j in range(4):
        r = 4 * j
        e(f"ld.global.v4.f32 {{%s{r}, %s{r + 1}, %s{r + 2}, %s{r + 3}}}, [%sw+{64 * j}];")
    for i in range(4):
        e(f"ld.global.f32 %z{i}, [%sum+{32 * i}];")
    e("add.u64 %sw, %sw, %swstep;")
    e("add.u64 %sum, %sum, %sumstep;")
    load = "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
    for d in range(3):
        for mi in range(2):
            e(f"{load} {quad('a', 8 * d + 4 * mi)}, [%rda+{d * PLANE + 512 * mi}];")
    for half in range(2):
        e(f"{load} {quad('b', 4 * half)}, [%rdb+{512 * half}];")
    for nj in range(4):
        lo = 4 * (nj // 2) + nj % 2
        frag = f"{{%b{lo},%b{lo + 2}}}"
        for mi in range(2):
            for d, kind in enumerate(("s8", "u8", "u8")):
                if d == 0:
                    for i in range(4):
                        e(f"mov.s32 %q{i}, 0;")
                else:
                    for i in range(4):
                        e(f"shl.b32 %q{i}, %q{i}, 8;")
                e(
                    f"mma.sync.aligned.m16n8k32.row.col.s32.{kind}.s8.s32 "
                    f"{quad('q', 0)},{quad('a', 8 * d + 4 * mi)},{frag},{quad('q', 0)};"
                )
            for i in range(4):
                v = 4 * (4 * mi + nj) + i
                s = 4 * nj + 2 * (i % 2)
                e(f"cvt.rn.f32.s32 %f, %q{i};")
                e(f"fma.rn.f32 %v{v}, %f, %s{s}, %v{v};")
                e(f"fma.rn.f32 %v{v}, %z{2 * mi + i // 2}, %s{s + 1}, %v{v};")
    e("add.u32 %rs, %rs, 1;")
    for ptr in ("rda", "rdb"):
        e(f"add.u32 %{ptr}, %{ptr}, {STAGE};")
    e(f"setp.eq.u32 %wrap, %rs, {STAGES};")
    e("@%wrap mov.u32 %rs, 0;")
    for ptr in ("rda", "rdb"):
        e(f"@%wrap sub.u32 %{ptr}, %{ptr}, {total};")
    e("sub.u32 %left, %left, 1;")
    e("setp.ne.u32 %more, %left, 0;")
    e("@%more bra HQ_LOOP;")
    e("cp.async.wait_group 0;")
    e("ld.param.u64 %y, [py];")
    e("mul.wide.u32 %plane, %m, %n;")
    e("cvt.u64.u32 %off, %seg;")
    e("mul.lo.u64 %off, %off, %plane;")
    e("shl.b64 %off, %off, 2;")
    e("add.u64 %y, %y, %off;")
    e("ld.param.u64 %x, [pxs];")
    e("mul.lo.u32 %t, %seg, %m;")
    e("cvt.u64.u32 %plane, %p;")
    for i in range(4):
        e(f"add.u32 %row, %g, {8 * i};")
        e("setp.lt.u32 %ok, %row, %m;")
        e(f"@!%ok bra HQ_END{i};")
        e("add.u32 %u, %t, %row;")
        e("mul.wide.u32 %off, %u, 4;")
        e("add.u64 %off, %x, %off;")
        e("ld.global.f32 %xs, [%off];")
        e("mul.wide.u32 %off, %row, %n;")
        e("add.u64 %off, %off, %plane;")
        e("shl.b64 %off, %off, 2;")
        e("add.u64 %off, %y, %off;")
        for nj in range(4):
            v = 4 * (4 * (i // 2) + nj) + 2 * (i % 2)
            e(f"mul.f32 %v{v}, %v{v}, %xs;")
            e(f"mul.f32 %v{v + 1}, %v{v + 1}, %xs;")
            e(f"st.global.v2.f32 [%off+{32 * nj}], {{%v{v}, %v{v + 1}}};")
        label(f"HQ_END{i}")
    e("ret;")
    out.append("}\n")
    return "\n".join(out)


def main():
    head = "// Generated by gen_hc_int.py. Do not edit by hand.\n"
    write("hc_int.ptx", head + MAT + ROWS + proj())


if __name__ == "__main__":
    main()
