"""Nhân ma trận của expert theo lô bằng Tensor Core: `mma_gath`, `mma_gu`, `mma_dn`.

Một warp giữ một ô 16 hàng × 32 cột (`mma_gu`) hoặc 16 × 64 (`mma_dn`), ghép từ các lệnh
`mma.sync m16n8k16`: đầu vào FP16, cộng dồn FP32. `gen_moe_group.py` dựng bản nhiều expert từ các kernel
này; bản nhanh hơn cho cỡ hay gặp nằm ở `moe_fast_mma.py`.
"""

from ptx_text import fill

GATH = """// Step B: gather rows idx[r] of f32 x [n, hidden] into f16 [m_pad, hidden]; rows >= m are zero.
// grid = m_pad, block = 256. hidden must be even.
.visible .entry mma_gath(
    .param .u64 px,
    .param .u64 pidx,
    .param .u64 pout,
    .param .u32 pm,
    .param .u32 phid
)
{
    .reg .pred %pv, %pc;
    .reg .f32 %v0, %v1;
    .reg .b32 %hh;
    .reg .u32 %r, %m, %hid, %c, %tok;
    .reg .u64 %x, %idx, %out, %src, %dst, %a;

    ld.param.u64 %x, [px];
    ld.param.u64 %idx, [pidx];
    ld.param.u64 %out, [pout];
    ld.param.u32 %m, [pm];
    ld.param.u32 %hid, [phid];
    mov.u32 %r, %ctaid.x;
    setp.lt.u32 %pv, %r, %m;
    mov.u32 %tok, 0;
    mul.wide.u32 %a, %r, 4;
    add.u64 %a, %idx, %a;
    @%pv ld.global.u32 %tok, [%a];
    mul.wide.u32 %src, %tok, %hid;
    shl.b64 %src, %src, 2;
    add.u64 %src, %x, %src;
    mul.wide.u32 %dst, %r, %hid;
    shl.b64 %dst, %dst, 1;
    add.u64 %dst, %out, %dst;
    mov.u32 %c, %tid.x;
    shl.b32 %c, %c, 1;
mg_loop:
    setp.ge.u32 %pc, %c, %hid;
    @%pc bra mg_done;
    mov.f32 %v0, 0f00000000;
    mov.f32 %v1, 0f00000000;
    mul.wide.u32 %a, %c, 4;
    add.u64 %a, %src, %a;
    @%pv ld.global.v2.f32 {%v0, %v1}, [%a];
    cvt.rn.f16x2.f32 %hh, %v1, %v0;
    mul.wide.u32 %a, %c, 2;
    add.u64 %a, %dst, %a;
    st.global.b32 [%a], %hh;
    add.u32 %c, %c, 512;
    bra mg_loop;
mg_done:
    ret;
}
"""

GU = """
// Step B: H = silu(A Wg^T) * (A Wu^T), FP16 Tensor Core mma.sync m16n8k16, FP32 accumulate.
// A f16 [m_pad, K] row-major, Wg/Wu f16 [N, K] row-major, H f16 [m_pad, N].
// block = 128 (4 warps), warp tile 16 x 32; grid = (N / 128, m_pad / 16). K % 16 == 0.
.visible .entry mma_gu(
    .param .u64 pa,
    .param .u64 pg,
    .param .u64 pu,
    .param .u64 ph,
    .param .u32 pk,
    .param .u32 pn
)
{
    .reg .pred %pk;
    .reg .b32 %a<4>, %b<2>, %hh;
    .reg .f32 %g<16>, %u<16>, %e, %one, %s0, %s1;
    .reg .u32 %tq, %warp, %lane, %gi, %ti, %r0, %col, %k, %n, %kk, %row;
    .reg .u64 %A, %G, %U, %H, %ra0, %ra1, %pgj<4>, %puj<4>, %t64, %ad;

    ld.param.u64 %A, [pa];
    ld.param.u64 %G, [pg];
    ld.param.u64 %U, [pu];
    ld.param.u64 %H, [ph];
    ld.param.u32 %k, [pk];
    ld.param.u32 %n, [pn];
    mov.u32 %tq, %tid.x;
    shr.u32 %warp, %tq, 5;
    and.b32 %lane, %tq, 31;
    shr.u32 %gi, %lane, 2;
    and.b32 %ti, %lane, 3;
    mov.u32 %r0, %ctaid.y;
    shl.b32 %r0, %r0, 4;
    mov.u32 %col, %ctaid.x;
    shl.b32 %col, %col, 2;
    add.u32 %col, %col, %warp;
    shl.b32 %col, %col, 5;
    add.u32 %row, %r0, %gi;
    mul.wide.u32 %ra0, %row, %k;
    cvt.u64.u32 %t64, %ti;
    shl.b64 %t64, %t64, 1;
    add.u64 %ra0, %ra0, %t64;
    shl.b64 %ra0, %ra0, 1;
    add.u64 %ra0, %A, %ra0;
    mul.wide.u32 %ad, %k, 16;
    add.u64 %ra1, %ra0, %ad;

<rows>
    mov.u32 %kk, 0;
mgu_loop:
    ld.global.b32 %a0, [%ra0];
    ld.global.b32 %a1, [%ra1];
    ld.global.b32 %a2, [%ra0+16];
    ld.global.b32 %a3, [%ra1+16];
    add.u64 %ra0, %ra0, 32;
    add.u64 %ra1, %ra1, 32;
<tiles>
    add.u32 %kk, %kk, 16;
    setp.lt.u32 %pk, %kk, %k;
    @%pk bra mgu_loop;
    mov.f32 %one, 0f3f800000;
<store>
    ret;
}
"""

DN = """
// Step B: gbuf[idx[r], :] += w[r] * (H Wd^T)[r, :] for r < m, FP16 mma.sync m16n8k16, FP32 accumulate.
// H f16 [m_pad, K], Wd f16 [N, K]. Tokens of one expert are unique: no races, no atomics.
// block = 128 (4 warps), warp tile 16 x 64; grid = (N / 256, m_pad / 16). K % 16 == 0.
.visible .entry mma_dn(
    .param .u64 pa,
    .param .u64 pw,
    .param .u64 pidx,
    .param .u64 pwt,
    .param .u64 pout,
    .param .u32 pk,
    .param .u32 pn,
    .param .u32 pm
)
{
    .reg .pred %pk, %pv;
    .reg .b32 %a<4>, %b<2>;
    .reg .f32 %c<32>, %w, %o0, %o1;
    .reg .u32 %tq, %warp, %lane, %gi, %ti, %r0, %col, %k, %n, %m, %kk, %row, %tok;
    .reg .u64 %A, %W, %I, %WT, %O, %ra0, %ra1, %pj<8>, %t64, %ad, %orow;

    ld.param.u64 %A, [pa];
    ld.param.u64 %W, [pw];
    ld.param.u64 %I, [pidx];
    ld.param.u64 %WT, [pwt];
    ld.param.u64 %O, [pout];
    ld.param.u32 %k, [pk];
    ld.param.u32 %n, [pn];
    ld.param.u32 %m, [pm];
    mov.u32 %tq, %tid.x;
    shr.u32 %warp, %tq, 5;
    and.b32 %lane, %tq, 31;
    shr.u32 %gi, %lane, 2;
    and.b32 %ti, %lane, 3;
    mov.u32 %r0, %ctaid.y;
    shl.b32 %r0, %r0, 4;
    mov.u32 %col, %ctaid.x;
    shl.b32 %col, %col, 2;
    add.u32 %col, %col, %warp;
    shl.b32 %col, %col, 6;
    add.u32 %row, %r0, %gi;
    mul.wide.u32 %ra0, %row, %k;
    cvt.u64.u32 %t64, %ti;
    shl.b64 %t64, %t64, 1;
    add.u64 %ra0, %ra0, %t64;
    shl.b64 %ra0, %ra0, 1;
    add.u64 %ra0, %A, %ra0;
    mul.wide.u32 %ad, %k, 16;
    add.u64 %ra1, %ra0, %ad;

<rows>
    mov.u32 %kk, 0;
mdn_loop:
    ld.global.b32 %a0, [%ra0];
    ld.global.b32 %a1, [%ra1];
    ld.global.b32 %a2, [%ra0+16];
    ld.global.b32 %a3, [%ra1+16];
    add.u64 %ra0, %ra0, 32;
    add.u64 %ra1, %ra1, 32;
<tiles>
    add.u32 %kk, %kk, 16;
    setp.lt.u32 %pk, %kk, %k;
    @%pk bra mdn_loop;
<store>
    ret;
}
"""

# silu(g) * u cho cột <c>.
GATE = """    neg.f32 %e, %g<c>;
    mul.f32 %e, %e, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %e, %e;
    add.f32 %e, %e, %one;
    div.rn.f32 %e, %one, %e;
    mul.f32 %g<c>, %g<c>, %e;
    mul.f32 %g<c>, %g<c>, %u<c>;
"""


def tile(sums, pointer):
    """Một lệnh `mma` trên 8 cột: `%<sums>` là bốn ô cộng dồn, `pointer` là con trỏ trọng số."""
    acc = "{" + ", ".join(f"%{sums[0]}{sums[1] + i}" for i in range(4)) + "}"
    return f"""    ld.global.b32 %b0, [{pointer}];
    ld.global.b32 %b1, [{pointer}+16];
    add.u64 {pointer}, {pointer}, 32;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {acc};
"""


def weight_rows(tiles, pointers):
    """Con trỏ tới hàng trọng số của từng nhóm 8 cột. `pointers`: cặp (thanh ghi, ma trận)."""
    out = ""
    for j in range(tiles):
        out += f"""    add.u32 %row, %col, {8 * j};
    add.u32 %row, %row, %gi;
    mul.wide.u32 %ad, %row, %k;
    add.u64 %ad, %ad, %t64;
    shl.b64 %ad, %ad, 1;
"""
        out += "".join(f"    add.u64 %{reg}{j}, %{matrix}, %ad;\n" for reg, matrix in pointers)
    return out


def mma_gu():
    """`h = silu(x · gate) * (x · up)`, ghi FP16."""
    rows = weight_rows(4, [("pgj", "G"), ("puj", "U")])
    rows += "".join(f"    mov.f32 %{reg}{c}, 0f00000000;\n" for c in range(16) for reg in "gu")
    tiles = "".join(tile(("g", 4 * j), f"%pgj{j}") + tile(("u", 4 * j), f"%puj{j}") for j in range(4))
    store = "".join(fill(GATE, c=str(c)) for c in range(16))
    for j in range(4):
        for half in range(2):
            c = 4 * j + 2 * half
            store += f"""    add.u32 %row, %r0, %gi;
    add.u32 %row, %row, {8 * half};
    mul.wide.u32 %ad, %row, %n;
    add.u32 %kk, %col, {8 * j};
    shl.b32 %tq, %ti, 1;
    add.u32 %kk, %kk, %tq;
    cvt.u64.u32 %t64, %kk;
    add.u64 %ad, %ad, %t64;
    shl.b64 %ad, %ad, 1;
    add.u64 %ad, %H, %ad;
    cvt.rn.f16x2.f32 %hh, %g{c + 1}, %g{c};
    st.global.b32 [%ad], %hh;
"""
    return fill(GU, rows=rows, tiles=tiles, store=store)


def mma_dn():
    """Cộng `w * (h · down)` vào hàng của từng token."""
    rows = weight_rows(8, [("pj", "W")])
    rows += "".join(f"    mov.f32 %c{c}, 0f00000000;\n" for c in range(32))
    tiles = "".join(tile(("c", 4 * j), f"%pj{j}") for j in range(8))
    store = ""
    for half in range(2):
        store += f"""    add.u32 %row, %r0, %gi;
    add.u32 %row, %row, {8 * half};
    setp.ge.u32 %pv, %row, %m;
    @%pv bra mdn_skip{half};
    mul.wide.u32 %ad, %row, 4;
    add.u64 %t64, %I, %ad;
    ld.global.u32 %tok, [%t64];
    add.u64 %t64, %WT, %ad;
    ld.global.f32 %w, [%t64];
    mul.wide.u32 %orow, %tok, %n;
    shl.b32 %kk, %ti, 1;
    add.u32 %kk, %kk, %col;
    cvt.u64.u32 %t64, %kk;
    add.u64 %orow, %orow, %t64;
    shl.b64 %orow, %orow, 2;
    add.u64 %orow, %O, %orow;
"""
        for j in range(8):
            c = 4 * j + 2 * half
            store += f"""    ld.global.v2.f32 {{%o0, %o1}}, [%orow+{32 * j}];
    fma.rn.f32 %o0, %w, %c{c}, %o0;
    fma.rn.f32 %o1, %w, %c{c + 1}, %o1;
    st.global.v2.f32 [%orow+{32 * j}], {{%o0, %o1}};
"""
        store += f"mdn_skip{half}:\n"
    return fill(DN, rows=rows, tiles=tiles, store=store)
