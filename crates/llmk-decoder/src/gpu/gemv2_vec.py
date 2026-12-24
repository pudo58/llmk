"""Kernel GEMV một vector `q4gemv2`/`q6gemv2`, bản batched `...b` và bản có đuôi silu `...ss`."""


def prologue(name, block_bytes, batched, silu):
    extra = ",\n    .param .u32 prank,\n    .param .f32 pscale" if silu else ""
    return f"""
.visible .entry {name}(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 pcols,
    .param .u32 prows,
    .param .u32 psplit{extra}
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


def scaled_silu(name):
    """Đuôi của bản `ss`: nhân `pscale`, hàng trước `prank` qua silu. Cùng lệnh với `scale_silu`."""
    return f"""    ld.param.u32 %u3, [prank];
    ld.param.f32 %t0, [pscale];
    mul.rn.f32 %acc, %acc, %t0;
    setp.ge.u32 %pin, %row, %u3;
    @%pin bra {name}_put;
    neg.f32 %t1, %acc;
    mul.rn.f32 %t1, %t1, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %t1, %t1;
    add.rn.f32 %t1, %t1, 0f3f800000;
    mov.f32 %t2, 0f3f800000;
    div.rn.f32 %t1, %t2, %t1;
    mul.rn.f32 %acc, %acc, %t1;
{name}_put:
"""


def epilogue(name, silu):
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
{scaled_silu(name) if silu else ""}    mul.wide.u32 %addr, %row, 4;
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


def q4(name, batched, silu=False):
    out = prologue(name, 144, batched, silu)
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
    out += epilogue(name, silu)
    return out


def q6(name, batched, silu=False):
    out = prologue(name, 210, batched, silu)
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
    out += epilogue(name, silu)
    return out
