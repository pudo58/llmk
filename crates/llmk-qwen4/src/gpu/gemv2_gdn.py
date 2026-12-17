"""Kernel `gdn2` (DeltaNet) cho `gen_gemv2.py`."""


def bfly(reg):
    out = ""
    for off in (16, 8, 4, 2, 1):
        out += f"""    shfl.sync.bfly.b32 %other, {reg}, {off}, 31, 0xffffffff;
    add.f32 {reg}, {reg}, %other;
"""
    return out


def gdn2(name="gdn2", silu=False):
    """Gated DeltaNet một token, d = 128, một khối 512 luồng mỗi head.

    State `s[j * d + i] = S[i][j]`: hàng `j` liền nhau. Warp `w` xử lý các hàng
    j = w + 16 r (r < 8); lane giữ i = 4 lane .. 4 lane + 3. Rồi RMS norm và cổng sigmoid(z)
    trên 4 warp đầu, như `gdn` cũ. `silu`: cổng `z * sigmoid(z)` (`qwen35moe`).
    """
    out = """
.visible .entry """ + name + """(
    .param .u64 ps,
    .param .u64 pq,
    .param .u64 pk,
    .param .u64 pv,
    .param .u64 pz,
    .param .u64 pg,
    .param .u64 pb,
    .param .u64 pnrm,
    .param .u64 po,
    .param .u32 pd,
    .param .u32 pnqk,
    .param .f32 peps
)
{
    .shared .align 16 .f32 gsh[128];
    .shared .align 16 .f32 gred[4];
    .reg .pred %p, %plane0, %pact;
    .reg .f32 %k<4>, %q<4>, %c<4>, %decay, %gv, %beta, %dot, %other, %dj, %vv, %scale;
    .reg .f32 %ov, %sum, %nw, %zv, %part, %inv, %one, %eps;
    .reg .u32 %tx, %warp, %lane, %head, %qk, %nqk, %r, %j, %u0, %u1, %d;
    .reg .u64 %s, %qb, %kb, %vb, %zb, %ob, %nb, %addr, %t64, %srow, %lo;

    ld.param.u32 %d, [pd];
    ld.param.u32 %nqk, [pnqk];
    ld.param.f32 %eps, [peps];
    mov.u32 %tx, %tid.x;
    shr.u32 %warp, %tx, 5;
    and.b32 %lane, %tx, 31;
    setp.eq.u32 %plane0, %lane, 0;
    mov.u32 %head, %ctaid.x;
    mov.f32 %one, 0f3f800000;
    rem.u32 %qk, %head, %nqk;
    mul.wide.u32 %addr, %qk, 512;
    ld.param.u64 %qb, [pq];
    add.u64 %qb, %qb, %addr;
    ld.param.u64 %kb, [pk];
    add.u64 %kb, %kb, %addr;
    mul.wide.u32 %addr, %head, 512;
    ld.param.u64 %vb, [pv];
    add.u64 %vb, %vb, %addr;
    ld.param.u64 %zb, [pz];
    add.u64 %zb, %zb, %addr;
    ld.param.u64 %ob, [po];
    add.u64 %ob, %ob, %addr;
    ld.param.u64 %nb, [pnrm];
    ld.param.u64 %s, [ps];
    mul.wide.u32 %addr, %head, 65536;
    add.u64 %s, %s, %addr;
    mul.wide.u32 %lo, %lane, 16;
    add.u64 %addr, %kb, %lo;
    ld.global.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    add.u64 %addr, %qb, %lo;
    ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    mul.wide.u32 %addr, %head, 4;
    ld.param.u64 %t64, [pg];
    add.u64 %t64, %t64, %addr;
    ld.global.f32 %gv, [%t64];
    ld.param.u64 %t64, [pb];
    add.u64 %t64, %t64, %addr;
    ld.global.f32 %beta, [%t64];
    mul.f32 %decay, %gv, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %decay, %decay;
    cvt.rn.f32.u32 %inv, %d;
    sqrt.rn.f32 %inv, %inv;
    div.rn.f32 %scale, %one, %inv;
    mov.u32 %r, 0;
gdn2_row:
    setp.ge.u32 %p, %r, 8;
    @%p bra gdn2_rows_done;
    shl.b32 %j, %r, 4;
    add.u32 %j, %j, %warp;
    mul.wide.u32 %srow, %j, 512;
    add.u64 %srow, %srow, %s;
    add.u64 %srow, %srow, %lo;
    ld.global.v4.f32 {%c0, %c1, %c2, %c3}, [%srow];
    mul.f32 %c0, %c0, %decay;
    mul.f32 %c1, %c1, %decay;
    mul.f32 %c2, %c2, %decay;
    mul.f32 %c3, %c3, %decay;
    mul.f32 %dot, %c0, %k0;
    fma.rn.f32 %dot, %c1, %k1, %dot;
    fma.rn.f32 %dot, %c2, %k2, %dot;
    fma.rn.f32 %dot, %c3, %k3, %dot;
"""
    out += bfly("%dot")
    out += """    mul.wide.u32 %addr, %j, 4;
    add.u64 %addr, %vb, %addr;
    ld.global.f32 %vv, [%addr];
    sub.f32 %dj, %vv, %dot;
    mul.f32 %dj, %dj, %beta;
    fma.rn.f32 %c0, %k0, %dj, %c0;
    fma.rn.f32 %c1, %k1, %dj, %c1;
    fma.rn.f32 %c2, %k2, %dj, %c2;
    fma.rn.f32 %c3, %k3, %dj, %c3;
    st.global.v4.f32 [%srow], {%c0, %c1, %c2, %c3};
    mul.f32 %dot, %c0, %q0;
    fma.rn.f32 %dot, %c1, %q1, %dot;
    fma.rn.f32 %dot, %c2, %q2, %dot;
    fma.rn.f32 %dot, %c3, %q3, %dot;
"""
    out += bfly("%dot")
    out += """    mul.f32 %dot, %dot, %scale;
    mov.u32 %u0, gsh;
    shl.b32 %u1, %j, 2;
    add.u32 %u0, %u0, %u1;
    @%plane0 st.shared.f32 [%u0], %dot;
    add.u32 %r, %r, 1;
    bra gdn2_row;
gdn2_rows_done:
    bar.sync 0;
    setp.lt.u32 %pact, %tx, 128;
    @!%pact bra gdn2_done;
    mov.u32 %u0, gsh;
    shl.b32 %u1, %tx, 2;
    add.u32 %u0, %u0, %u1;
    ld.shared.f32 %ov, [%u0];
    mul.f32 %sum, %ov, %ov;
"""
    out += bfly("%sum")
    out += """    mov.u32 %u0, gred;
    shl.b32 %u1, %warp, 2;
    add.u32 %u0, %u0, %u1;
    @%plane0 st.shared.f32 [%u0], %sum;
    bar.sync 1, 128;
    mov.u32 %u0, gred;
    ld.shared.v4.f32 {%c0, %c1, %c2, %c3}, [%u0];
    add.f32 %sum, %c0, %c1;
    add.f32 %sum, %sum, %c2;
    add.f32 %sum, %sum, %c3;
    cvt.rn.f32.u32 %inv, %d;
    div.rn.f32 %sum, %sum, %inv;
    add.f32 %sum, %sum, %eps;
    sqrt.rn.f32 %inv, %sum;
    div.rn.f32 %inv, %one, %inv;
    mul.wide.u32 %addr, %tx, 4;
    add.u64 %t64, %nb, %addr;
    ld.global.f32 %nw, [%t64];
    add.u64 %t64, %zb, %addr;
    ld.global.f32 %zv, [%t64];
    neg.f32 %part, %zv;
    mul.f32 %part, %part, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %part, %part;
    add.f32 %part, %part, %one;
    div.rn.f32 %part, %one, %part;
"""
    if silu:
        out += """    mul.f32 %part, %part, %zv;
"""
    out += """    mul.f32 %ov, %ov, %inv;
    mul.f32 %ov, %ov, %nw;
    mul.f32 %ov, %ov, %part;
    add.u64 %t64, %ob, %addr;
    st.global.f32 [%t64], %ov;
gdn2_done:
    ret;
}
"""
    return out
