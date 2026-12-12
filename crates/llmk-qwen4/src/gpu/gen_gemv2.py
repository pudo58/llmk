"""Sinh kernel `q4gemv2` và `q6gemv2` (PTX) cho `gemv.ptx`.

Chạy: python crates/llmk-qwen4/src/gpu/gen_gemv2.py
Script thay phần giữa hai dấu `// gemv2 begin` / `// gemv2 end` ở cuối `gemv.ptx`.

Bản `...b` (batched) chạy nhiều ma trận cùng hình dạng trong một lần launch: `pw`, `px`, `py`
trỏ tới bảng u64 trên device, phần tử thứ `ctaid.y` là con trỏ của ma trận đó.

Khối 128 luồng = 4 warp. `psplit` (1, 2 hoặc 4) là số warp chia một hàng; mỗi khối xử lý
4 / psplit hàng. Cộng từng warp rồi cộng các warp của một hàng theo thứ tự warp, nên kết quả
không phụ thuộc lịch chạy. `px` phải căn 16 byte.
"""


def prologue(name, block_bytes, batched):
    return f"""
.visible .entry {name}(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 pcols,
    .param .u32 prows,
    .param .u32 psplit
)
{{
    .shared .align 16 .f32 red[4];
    .reg .pred %pvalid, %pin, %p0, %phi, %plane0, %pfirst;
    .reg .b16 %h0, %h1;
    .reg .f32 %acc, %d, %dmin, %t0, %t1, %t2, %t3, %other;
    .reg .f32 %x<16>;
    .reg .f32 %sq<4>, %sx<4>, %qf;
    .reg .u32 %tix, %warp, %lane, %split, %rpb, %row, %rows, %cols, %nblocks, %part;
    .reg .u32 %b, %step, %u0, %u1, %u2, %u3, %u4, %u5, %u6, %w0, %w1, %w2, %q, %t, %n, %l, %j, %is;
    .reg .u32 %sc0, %sc1, %m0, %m1;
    .reg .s32 %s0, %s1, %s2, %s3, %sq_i;
    .reg .u64 %w, %x, %y, %rowbase, %base, %addr, %xaddr, %r64, %stride;

    ld.param.u64 %w, [pw];
    ld.param.u64 %x, [px];
    ld.param.u64 %y, [py];
    ld.param.u32 %cols, [pcols];
    ld.param.u32 %rows, [prows];
    ld.param.u32 %split, [psplit];
{table(batched)}    mov.u32 %tix, %tid.x;
    shr.u32 %warp, %tix, 5;
    and.b32 %lane, %tix, 31;
    mov.u32 %u0, 4;
    div.u32 %rpb, %u0, %split;
    div.u32 %row, %warp, %split;
    rem.u32 %part, %warp, %split;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, %rpb, %row;
    setp.lt.u32 %pvalid, %row, %rows;
    shr.u32 %nblocks, %cols, 8;
    mul.wide.u32 %stride, %nblocks, {block_bytes};
    cvt.u64.u32 %r64, %row;
    mul.lo.u64 %addr, %r64, %stride;
    add.u64 %rowbase, %w, %addr;
    mov.f32 %acc, 0f00000000;
"""


def table(batched):
    if not batched:
        return ""
    return """    mov.u32 %u0, %ctaid.y;
    mul.wide.u32 %addr, %u0, 8;
    add.u64 %r64, %w, %addr;
    ld.global.nc.u64 %w, [%r64];
    // L16: empty slot (null weight pointer) from moe_route: the whole block exits.
    setp.eq.u64 %p0, %w, 0;
    @%p0 ret;
    add.u64 %r64, %x, %addr;
    ld.global.nc.u64 %x, [%r64];
    add.u64 %r64, %y, %addr;
    ld.global.nc.u64 %y, [%r64];
"""


def epilogue(name):
    return f"""
{name}_reduce:
    shfl.sync.down.b32 %other, %acc, 16, 31, 0xffffffff;
    add.f32 %acc, %acc, %other;
    shfl.sync.down.b32 %other, %acc, 8, 31, 0xffffffff;
    add.f32 %acc, %acc, %other;
    shfl.sync.down.b32 %other, %acc, 4, 31, 0xffffffff;
    add.f32 %acc, %acc, %other;
    shfl.sync.down.b32 %other, %acc, 2, 31, 0xffffffff;
    add.f32 %acc, %acc, %other;
    shfl.sync.down.b32 %other, %acc, 1, 31, 0xffffffff;
    add.f32 %acc, %acc, %other;
    setp.eq.u32 %plane0, %lane, 0;
    mov.u32 %u0, red;
    shl.b32 %u1, %warp, 2;
    add.u32 %u0, %u0, %u1;
    @%plane0 st.shared.f32 [%u0], %acc;
    bar.sync 0;
    setp.eq.u32 %pfirst, %part, 0;
    and.pred %p0, %plane0, %pfirst;
    and.pred %p0, %p0, %pvalid;
    @!%p0 bra {name}_done;
    ld.shared.f32 %acc, [%u0];
    mov.u32 %u2, 1;
{name}_sum:
    setp.ge.u32 %pin, %u2, %split;
    @%pin bra {name}_store;
    add.u32 %u0, %u0, 4;
    ld.shared.f32 %other, [%u0];
    add.f32 %acc, %acc, %other;
    add.u32 %u2, %u2, 1;
    bra {name}_sum;
{name}_store:
    mul.wide.u32 %addr, %row, 4;
    add.u64 %addr, %y, %addr;
    st.global.f32 [%addr], %acc;
{name}_done:
    ret;
}}
"""


def load_x(dst_regs, col_reg):
    """`dst_regs` 4 thanh ghi, đọc x[col .. col+4] (căn 16 byte)."""
    return f"""    mul.wide.u32 %xaddr, {col_reg}, 4;
    add.u64 %xaddr, %x, %xaddr;
    ld.global.nc.v4.f32 {{{', '.join(dst_regs)}}}, [%xaddr];
"""


def q4(name, batched):
    out = prologue(name, 144, batched)
    # Lane: chunk j = lane/8 (64 giá trị), l = (lane%8)*4. Một warp một siêu khối mỗi vòng.
    out += f"""    shr.u32 %j, %lane, 3;
    and.b32 %l, %lane, 7;
    shl.b32 %l, %l, 2;
    setp.ge.u32 %phi, %j, 2;
    shl.b32 %is, %j, 1;
    mov.u32 %b, %part;
    @!%pvalid bra {name}_reduce;
{name}_loop:
    setp.ge.u32 %p0, %b, %nblocks;
    @%p0 bra {name}_reduce;
    mul.wide.u32 %addr, %b, 144;
    add.u64 %base, %rowbase, %addr;
    ld.global.nc.v2.b16 {{%h0, %h1}}, [%base];
    cvt.f32.f16 %d, %h0;
    cvt.f32.f16 %dmin, %h1;
"""
    # Thang đo hai khối con is, is+1 (get_scale_min_k4).
    for k, (sc, m) in enumerate([("%sc0", "%m0"), ("%sc1", "%m1")]):
        out += f"""    add.u32 %u0, %is, {k};
    // q[is]
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.u8 %u1, [%addr+4];
    // q[is+4]
    ld.global.nc.u8 %u2, [%addr+8];
    // q[is-4] (only when is >= 4)
    @%phi ld.global.nc.u8 %u3, [%addr];
    @!%phi mov.u32 %u3, 0;
    and.b32 %u4, %u1, 63;
    and.b32 %u5, %u2, 63;
    // high branch
    and.b32 %u6, %u2, 15;
    shr.u32 %w0, %u3, 6;
    shl.b32 %w0, %w0, 4;
    or.b32 %u6, %u6, %w0;
    shr.u32 %w1, %u2, 4;
    shr.u32 %w0, %u1, 6;
    shl.b32 %w0, %w0, 4;
    or.b32 %w1, %w1, %w0;
    selp.u32 {sc}, %u6, %u4, %phi;
    selp.u32 {m}, %w1, %u5, %phi;
"""
    out += """    // qs: byte 16 + 32j + l .. +3
    shl.b32 %u0, %j, 5;
    add.u32 %u0, %u0, %l;
    add.u32 %u0, %u0, 16;
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.u32 %q, [%addr];
    // column: b*256 + 64j + l
    shl.b32 %u0, %b, 8;
    shl.b32 %u1, %j, 6;
    add.u32 %u0, %u0, %u1;
    add.u32 %u0, %u0, %l;
"""
    out += load_x(["%x0", "%x1", "%x2", "%x3"], "%u0")
    out += "    add.u32 %u0, %u0, 32;\n"
    out += load_x(["%x4", "%x5", "%x6", "%x7"], "%u0")
    for half, (sq, sx) in enumerate([("%sq0", "%sx0"), ("%sq1", "%sx1")]):
        out += f"    mov.f32 {sq}, 0f00000000;\n    mov.f32 {sx}, 0f00000000;\n"
        for k in range(4):
            xr = f"%x{half * 4 + k}"
            out += f"""    bfe.u32 %u1, %q, {8 * k + 4 * half}, 4;
    cvt.rn.f32.u32 %qf, %u1;
    fma.rn.f32 {sq}, %qf, {xr}, {sq};
    add.f32 {sx}, {sx}, {xr};
"""
    out += """    cvt.rn.f32.u32 %t0, %sc0;
    cvt.rn.f32.u32 %t1, %m0;
    cvt.rn.f32.u32 %t2, %sc1;
    cvt.rn.f32.u32 %t3, %m1;
    mul.f32 %t0, %t0, %d;
    mul.f32 %t1, %t1, %dmin;
    mul.f32 %t2, %t2, %d;
    mul.f32 %t3, %t3, %dmin;
    fma.rn.f32 %acc, %t0, %sq0, %acc;
    neg.f32 %t1, %t1;
    fma.rn.f32 %acc, %t1, %sx0, %acc;
    fma.rn.f32 %acc, %t2, %sq1, %acc;
    neg.f32 %t3, %t3;
    fma.rn.f32 %acc, %t3, %sx1, %acc;
    add.u32 %b, %b, %split;
"""
    out += f"    bra {name}_loop;\n"
    out += epilogue(name)
    return out


def q6(name, batched):
    out = prologue(name, 210, batched)
    # Nửa warp h = lane/16 xử lý siêu khối b + h. t = lane%16: n = t/8, l = (t%8)*4.
    out += f"""    shr.u32 %u0, %lane, 4;
    and.b32 %t, %lane, 15;
    shr.u32 %n, %t, 3;
    and.b32 %l, %t, 7;
    shl.b32 %l, %l, 2;
    shr.u32 %is, %l, 4;
    shl.b32 %b, %part, 1;
    add.u32 %b, %b, %u0;
    shl.b32 %step, %split, 1;
    @!%pvalid bra {name}_reduce;
{name}_loop:
    // Warp-uniform exit: stop when the first half-warp block is past the end.
    shr.u32 %u1, %lane, 4;
    sub.u32 %u0, %b, %u1;
    setp.ge.u32 %p0, %u0, %nblocks;
    @%p0 bra {name}_reduce;
    setp.lt.u32 %pin, %b, %nblocks;
    @!%pin bra {name}_next;
    mul.wide.u32 %addr, %b, 210;
    add.u64 %base, %rowbase, %addr;
    ld.global.nc.b16 %h0, [%base+208];
    cvt.f32.f16 %d, %h0;
    // ql[64n + l], ql[64n + 32 + l], qh[128 + 32n + l]: two u16 per word (blocks are 2-byte aligned).
    shl.b32 %u0, %n, 6;
    add.u32 %u0, %u0, %l;
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.b16 %h0, [%addr];
    ld.global.nc.b16 %h1, [%addr+2];
    mov.b32 %w0, {{%h0, %h1}};
    ld.global.nc.b16 %h0, [%addr+32];
    ld.global.nc.b16 %h1, [%addr+34];
    mov.b32 %w1, {{%h0, %h1}};
    shl.b32 %u0, %n, 5;
    add.u32 %u0, %u0, %l;
    add.u32 %u0, %u0, 128;
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.b16 %h0, [%addr];
    ld.global.nc.b16 %h1, [%addr+2];
    mov.b32 %w2, {{%h0, %h1}};
    // int8 scales: sc[8n + is + 0, 2, 4, 6]
    shl.b32 %u0, %n, 3;
    add.u32 %u0, %u0, %is;
    add.u32 %u0, %u0, 192;
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.s8 %s0, [%addr];
    ld.global.nc.s8 %s1, [%addr+2];
    ld.global.nc.s8 %s2, [%addr+4];
    ld.global.nc.s8 %s3, [%addr+6];
    // column: b*256 + 128n + l
    shl.b32 %u0, %b, 8;
    shl.b32 %u1, %n, 7;
    add.u32 %u0, %u0, %u1;
    add.u32 %u0, %u0, %l;
"""
    for g in range(4):
        regs = [f"%x{4 * g + k}" for k in range(4)]
        out += load_x(regs, "%u0")
        if g < 3:
            out += "    add.u32 %u0, %u0, 32;\n"
    # Bốn nhóm: (từ ql, dịch nibble ql, dịch 2 bit qh)
    groups = [("%w0", 0, 0), ("%w1", 0, 2), ("%w0", 4, 4), ("%w1", 4, 6)]
    for g, (wq, qshift, hshift) in enumerate(groups):
        out += f"    mov.f32 %sq{g}, 0f00000000;\n"
        for k in range(4):
            out += f"""    bfe.u32 %u1, {wq}, {8 * k + qshift}, 4;
    bfe.u32 %u2, %w2, {8 * k + hshift}, 2;
    shl.b32 %u2, %u2, 4;
    or.b32 %u1, %u1, %u2;
    sub.s32 %sq_i, %u1, 32;
    cvt.rn.f32.s32 %qf, %sq_i;
    fma.rn.f32 %sq{g}, %qf, %x{4 * g + k}, %sq{g};
"""
    out += """    cvt.rn.f32.s32 %t0, %s0;
    cvt.rn.f32.s32 %t1, %s1;
    cvt.rn.f32.s32 %t2, %s2;
    cvt.rn.f32.s32 %t3, %s3;
    mul.f32 %t0, %t0, %sq0;
    fma.rn.f32 %t0, %t1, %sq1, %t0;
    fma.rn.f32 %t0, %t2, %sq2, %t0;
    fma.rn.f32 %t0, %t3, %sq3, %t0;
    fma.rn.f32 %acc, %d, %t0, %acc;
"""
    out += f"""{name}_next:
    add.u32 %b, %b, %step;
    bra {name}_loop;
"""
    out += epilogue(name)
    return out


def bfly(reg):
    out = ""
    for off in (16, 8, 4, 2, 1):
        out += f"""    shfl.sync.bfly.b32 %other, {reg}, {off}, 31, 0xffffffff;
    add.f32 {reg}, {reg}, %other;
"""
    return out


def gdn2():
    """Gated DeltaNet một token, d = 128, một khối 512 luồng mỗi head.

    State `s[j * d + i] = S[i][j]`: hàng `j` liền nhau. Warp `w` xử lý các hàng
    j = w + 16 r (r < 8); lane giữ i = 4 lane .. 4 lane + 3. Rồi RMS norm và cổng sigmoid(z)
    trên 4 warp đầu, như `gdn` cũ.
    """
    out = """
.visible .entry gdn2(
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
    mul.f32 %ov, %ov, %inv;
    mul.f32 %ov, %ov, %nw;
    mul.f32 %ov, %ov, %part;
    add.u64 %t64, %ob, %addr;
    st.global.f32 [%t64], %ov;
gdn2_done:
    ret;
}
"""
    return out


# ---------------------------------------------------------------------------
# Bản nhiều vector (prefill theo lô): mỗi khối đọc một khối lượng tử một lần rồi nhân với
# T vector x liên tiếp (x: [m, cols], y: [m, rows], ctaid.y = nhóm T vector). Với từng vector,
# phép tính và thứ tự cộng giống hệt q4gemv2/q6gemv2 nên kết quả trùng từng bit.


def prologue_m(name, block_bytes, tile):
    out = f"""
.visible .entry {name}(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 pcols,
    .param .u32 prows,
    .param .u32 psplit,
    .param .u32 pm
)
{{
    .shared .align 16 .f32 red[{4 * tile}];
    .reg .pred %pvalid, %pin, %p0, %phi, %plane0, %pfirst, %pv<{tile}>;
    .reg .b16 %h0, %h1;
    .reg .f32 %d, %dmin, %t0, %t1, %t2, %t3, %other, %sum;
    .reg .f32 %acc<{tile}>, %x<16>, %qv<16>;
    .reg .f32 %sq<4>, %sx<4>, %qf;
    .reg .u32 %tix, %warp, %lane, %split, %rpb, %row, %rows, %cols, %nblocks, %part;
    .reg .u32 %b, %step, %u0, %u1, %u2, %u3, %u4, %u5, %u6, %w0, %w1, %w2, %q, %t, %n, %l, %j, %is;
    .reg .u32 %sc0, %sc1, %m0, %m1, %mbase, %mcount, %col;
    .reg .s32 %s0, %s1, %s2, %s3, %sq_i;
    .reg .u64 %w, %x, %y, %rowbase, %base, %addr, %xaddr, %r64, %stride, %xb<{tile}>, %yb<{tile}>;

    ld.param.u64 %w, [pw];
    ld.param.u64 %x, [px];
    ld.param.u64 %y, [py];
    ld.param.u32 %cols, [pcols];
    ld.param.u32 %rows, [prows];
    ld.param.u32 %split, [psplit];
    ld.param.u32 %mcount, [pm];
    mov.u32 %u0, %ctaid.y;
    mul.lo.u32 %mbase, %u0, {tile};
"""
    for k in range(tile):
        out += f"""    add.u32 %u1, %mbase, {k};
    setp.lt.u32 %pv{k}, %u1, %mcount;
    mul.wide.u32 %addr, %u1, %cols;
    shl.b64 %addr, %addr, 2;
    add.u64 %xb{k}, %x, %addr;
    mul.wide.u32 %addr, %u1, %rows;
    shl.b64 %addr, %addr, 2;
    add.u64 %yb{k}, %y, %addr;
    mov.f32 %acc{k}, 0f00000000;
"""
    out += f"""    mov.u32 %tix, %tid.x;
    shr.u32 %warp, %tix, 5;
    and.b32 %lane, %tix, 31;
    mov.u32 %u0, 4;
    div.u32 %rpb, %u0, %split;
    div.u32 %row, %warp, %split;
    rem.u32 %part, %warp, %split;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, %rpb, %row;
    setp.lt.u32 %pvalid, %row, %rows;
    shr.u32 %nblocks, %cols, 8;
    mul.wide.u32 %stride, %nblocks, {block_bytes};
    cvt.u64.u32 %r64, %row;
    mul.lo.u64 %addr, %r64, %stride;
    add.u64 %rowbase, %w, %addr;
"""
    return out


def epilogue_m(name, tile):
    out = f"{name}_reduce:\n    setp.eq.u32 %plane0, %lane, 0;\n"
    for k in range(tile):
        for off in (16, 8, 4, 2, 1):
            out += f"""    shfl.sync.down.b32 %other, %acc{k}, {off}, 31, 0xffffffff;
    add.f32 %acc{k}, %acc{k}, %other;
"""
        out += f"""    mov.u32 %u0, red;
    shl.b32 %u1, %warp, 2;
    add.u32 %u0, %u0, %u1;
    add.u32 %u0, %u0, {16 * k};
    @%plane0 st.shared.f32 [%u0], %acc{k};
"""
    out += f"""    bar.sync 0;
    setp.eq.u32 %pfirst, %part, 0;
    and.pred %p0, %plane0, %pfirst;
    and.pred %p0, %p0, %pvalid;
    @!%p0 bra {name}_done;
    mul.wide.u32 %r64, %row, 4;
"""
    for k in range(tile):
        out += f"""    @!%pv{k} bra {name}_done;
    mov.u32 %u0, red;
    shl.b32 %u1, %warp, 2;
    add.u32 %u0, %u0, %u1;
    add.u32 %u0, %u0, {16 * k};
    ld.shared.f32 %sum, [%u0];
    mov.u32 %u2, 1;
{name}_sum{k}:
    setp.ge.u32 %pin, %u2, %split;
    @%pin bra {name}_store{k};
    add.u32 %u0, %u0, 4;
    ld.shared.f32 %other, [%u0];
    add.f32 %sum, %sum, %other;
    add.u32 %u2, %u2, 1;
    bra {name}_sum{k};
{name}_store{k}:
    add.u64 %addr, %yb{k}, %r64;
    st.global.f32 [%addr], %sum;
"""
    out += f"""{name}_done:
    ret;
}}
"""
    return out


def load_xm(dst_regs, k):
    return f"""    mul.wide.u32 %xaddr, %u0, 4;
    add.u64 %xaddr, %xb{k}, %xaddr;
    ld.global.nc.v4.f32 {{{', '.join(dst_regs)}}}, [%xaddr];
"""


def q4m(name, tile):
    out = prologue_m(name, 144, tile)
    out += f"""    shr.u32 %j, %lane, 3;
    and.b32 %l, %lane, 7;
    shl.b32 %l, %l, 2;
    setp.ge.u32 %phi, %j, 2;
    shl.b32 %is, %j, 1;
    mov.u32 %b, %part;
    @!%pvalid bra {name}_reduce;
{name}_loop:
    setp.ge.u32 %p0, %b, %nblocks;
    @%p0 bra {name}_reduce;
    mul.wide.u32 %addr, %b, 144;
    add.u64 %base, %rowbase, %addr;
    ld.global.nc.v2.b16 {{%h0, %h1}}, [%base];
    cvt.f32.f16 %d, %h0;
    cvt.f32.f16 %dmin, %h1;
"""
    for k, (sc, m) in enumerate([("%sc0", "%m0"), ("%sc1", "%m1")]):
        out += f"""    add.u32 %u0, %is, {k};
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.u8 %u1, [%addr+4];
    ld.global.nc.u8 %u2, [%addr+8];
    @%phi ld.global.nc.u8 %u3, [%addr];
    @!%phi mov.u32 %u3, 0;
    and.b32 %u4, %u1, 63;
    and.b32 %u5, %u2, 63;
    and.b32 %u6, %u2, 15;
    shr.u32 %w0, %u3, 6;
    shl.b32 %w0, %w0, 4;
    or.b32 %u6, %u6, %w0;
    shr.u32 %w1, %u2, 4;
    shr.u32 %w0, %u1, 6;
    shl.b32 %w0, %w0, 4;
    or.b32 %w1, %w1, %w0;
    selp.u32 {sc}, %u6, %u4, %phi;
    selp.u32 {m}, %w1, %u5, %phi;
"""
    out += """    shl.b32 %u0, %j, 5;
    add.u32 %u0, %u0, %l;
    add.u32 %u0, %u0, 16;
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.u32 %q, [%addr];
    shl.b32 %col, %b, 8;
    shl.b32 %u1, %j, 6;
    add.u32 %col, %col, %u1;
    add.u32 %col, %col, %l;
"""
    for half in range(2):
        for k in range(4):
            out += f"""    bfe.u32 %u1, %q, {8 * k + 4 * half}, 4;
    cvt.rn.f32.u32 %qv{half * 4 + k}, %u1;
"""
    out += """    cvt.rn.f32.u32 %t0, %sc0;
    cvt.rn.f32.u32 %t1, %m0;
    cvt.rn.f32.u32 %t2, %sc1;
    cvt.rn.f32.u32 %t3, %m1;
    mul.f32 %t0, %t0, %d;
    mul.f32 %t1, %t1, %dmin;
    mul.f32 %t2, %t2, %d;
    mul.f32 %t3, %t3, %dmin;
    neg.f32 %t1, %t1;
    neg.f32 %t3, %t3;
"""
    for v in range(tile):
        out += f"    @!%pv{v} bra {name}_v{v};\n    mov.u32 %u0, %col;\n"
        out += load_xm(["%x0", "%x1", "%x2", "%x3"], v)
        out += "    add.u32 %u0, %u0, 32;\n"
        out += load_xm(["%x4", "%x5", "%x6", "%x7"], v)
        for half, (sq, sx) in enumerate([("%sq0", "%sx0"), ("%sq1", "%sx1")]):
            out += f"    mov.f32 {sq}, 0f00000000;\n    mov.f32 {sx}, 0f00000000;\n"
            for k in range(4):
                xr = f"%x{half * 4 + k}"
                out += f"""    fma.rn.f32 {sq}, %qv{half * 4 + k}, {xr}, {sq};
    add.f32 {sx}, {sx}, {xr};
"""
        out += f"""    fma.rn.f32 %acc{v}, %t0, %sq0, %acc{v};
    fma.rn.f32 %acc{v}, %t1, %sx0, %acc{v};
    fma.rn.f32 %acc{v}, %t2, %sq1, %acc{v};
    fma.rn.f32 %acc{v}, %t3, %sx1, %acc{v};
{name}_v{v}:
"""
    out += f"    add.u32 %b, %b, %split;\n    bra {name}_loop;\n"
    out += epilogue_m(name, tile)
    return out


def q6m(name, tile):
    out = prologue_m(name, 210, tile)
    out += f"""    shr.u32 %u0, %lane, 4;
    and.b32 %t, %lane, 15;
    shr.u32 %n, %t, 3;
    and.b32 %l, %t, 7;
    shl.b32 %l, %l, 2;
    shr.u32 %is, %l, 4;
    shl.b32 %b, %part, 1;
    add.u32 %b, %b, %u0;
    shl.b32 %step, %split, 1;
    @!%pvalid bra {name}_reduce;
{name}_loop:
    shr.u32 %u1, %lane, 4;
    sub.u32 %u0, %b, %u1;
    setp.ge.u32 %p0, %u0, %nblocks;
    @%p0 bra {name}_reduce;
    setp.lt.u32 %pin, %b, %nblocks;
    @!%pin bra {name}_next;
    mul.wide.u32 %addr, %b, 210;
    add.u64 %base, %rowbase, %addr;
    ld.global.nc.b16 %h0, [%base+208];
    cvt.f32.f16 %d, %h0;
    shl.b32 %u0, %n, 6;
    add.u32 %u0, %u0, %l;
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.b16 %h0, [%addr];
    ld.global.nc.b16 %h1, [%addr+2];
    mov.b32 %w0, {{%h0, %h1}};
    ld.global.nc.b16 %h0, [%addr+32];
    ld.global.nc.b16 %h1, [%addr+34];
    mov.b32 %w1, {{%h0, %h1}};
    shl.b32 %u0, %n, 5;
    add.u32 %u0, %u0, %l;
    add.u32 %u0, %u0, 128;
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.b16 %h0, [%addr];
    ld.global.nc.b16 %h1, [%addr+2];
    mov.b32 %w2, {{%h0, %h1}};
    shl.b32 %u0, %n, 3;
    add.u32 %u0, %u0, %is;
    add.u32 %u0, %u0, 192;
    cvt.u64.u32 %addr, %u0;
    add.u64 %addr, %base, %addr;
    ld.global.nc.s8 %s0, [%addr];
    ld.global.nc.s8 %s1, [%addr+2];
    ld.global.nc.s8 %s2, [%addr+4];
    ld.global.nc.s8 %s3, [%addr+6];
    shl.b32 %col, %b, 8;
    shl.b32 %u1, %n, 7;
    add.u32 %col, %col, %u1;
    add.u32 %col, %col, %l;
    cvt.rn.f32.s32 %t0, %s0;
    cvt.rn.f32.s32 %t1, %s1;
    cvt.rn.f32.s32 %t2, %s2;
    cvt.rn.f32.s32 %t3, %s3;
"""
    groups = [("%w0", 0, 0), ("%w1", 0, 2), ("%w0", 4, 4), ("%w1", 4, 6)]
    for g, (wq, qshift, hshift) in enumerate(groups):
        for k in range(4):
            out += f"""    bfe.u32 %u1, {wq}, {8 * k + qshift}, 4;
    bfe.u32 %u2, %w2, {8 * k + hshift}, 2;
    shl.b32 %u2, %u2, 4;
    or.b32 %u1, %u1, %u2;
    sub.s32 %sq_i, %u1, 32;
    cvt.rn.f32.s32 %qv{4 * g + k}, %sq_i;
"""
    for v in range(tile):
        out += f"    @!%pv{v} bra {name}_v{v};\n    mov.u32 %u0, %col;\n"
        for g in range(4):
            out += load_xm([f"%x{4 * g + k}" for k in range(4)], v)
            if g < 3:
                out += "    add.u32 %u0, %u0, 32;\n"
        for g in range(4):
            out += f"    mov.f32 %sq{g}, 0f00000000;\n"
            for k in range(4):
                out += f"    fma.rn.f32 %sq{g}, %qv{4 * g + k}, %x{4 * g + k}, %sq{g};\n"
        out += f"""    mul.f32 %sx0, %t0, %sq0;
    fma.rn.f32 %sx0, %t1, %sq1, %sx0;
    fma.rn.f32 %sx0, %t2, %sq2, %sx0;
    fma.rn.f32 %sx0, %t3, %sq3, %sx0;
    fma.rn.f32 %acc{v}, %d, %sx0, %acc{v};
{name}_v{v}:
"""
    out += f"""{name}_next:
    add.u32 %b, %b, %step;
    bra {name}_loop;
"""
    out += epilogue_m(name, tile)
    return out


if __name__ == "__main__":
    import pathlib

    path = pathlib.Path(__file__).with_name("gemv.ptx")
    # Đọc và ghi nguyên byte xuống dòng: một phần file cũ dùng CRLF.
    text = path.read_bytes().decode("utf-8")
    begin, end = "// gemv2 begin\n", "// gemv2 end\n"
    body = (
        begin
        + "// Generated by gen_gemv2.py. Do not edit by hand.\n"
        + q4("q4gemv2", False)
        + q6("q6gemv2", False)
        + q4("q4gemv2b", True)
        + q6("q6gemv2b", True)
        + q4m("q4gemm8", 8)
        + q6m("q6gemm8", 8)
        + gdn2()
        + end
    )
    # ptxas chỉ nhận ASCII.
    assert body.isascii(), "PTX sinh ra có ký tự không phải ASCII"
    if begin in text:
        head = text[: text.index(begin)]
        tail = text[text.index(end) + len(end) :]
        text = head + body + tail
    else:
        text = text.rstrip("\n") + "\n\n" + body
    path.write_bytes(text.encode("utf-8"))
