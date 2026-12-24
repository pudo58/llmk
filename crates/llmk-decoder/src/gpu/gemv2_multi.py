"""Kernel nhiều vector `q4gemm2`/`q6gemm2`/`q6gemm8` cho `gen_gemv2.py`."""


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
