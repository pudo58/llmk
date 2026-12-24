"""Kernel `q4gemmr` (nhiều hàng × nhiều vector mỗi warp) cho `gen_gemv2.py`."""

from gemv2_multi import load_xm


# PREFILL_1000 muc 3: Q4_K nhieu vector, moi warp R hang x T vector (R*T = 32).
# Cung anh xa lan -> cot va cung chuoi phep tinh cho tung (hang, vector) nhu q4gemv2/q4gemm2:
# sq la chuoi fma tu 0, sx la chuoi add tu 0, acc += t0*sq0, t1*sx0, t2*sq1, t3*sx1 theo khoi b.
# Khac: x nap mot lan cho R hang, sx tinh mot lan cho R hang (cung gia tri), va 32 dau ra cua warp
# cong qua cac lan bang butterfly chuyen vi. Moi buoc ghep dung cac cap lan cua cay shfl.down
# (16, 8, 4, 2, 1), phep cong so thuc giao hoan, nen moi dau ra trung tung bit voi q4gemv2.
# Sau 5 buoc lan L giu dau ra o = L: hang L / T, vector L % T. Cong cac warp cua mot hang
# (psplit) theo thu tu warp nhu epilogue.


def q4r(name, R=4, T=8):
    assert R * T == 32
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
    .shared .align 16 .f32 red[128];
    .reg .pred %pin, %p0, %phi, %pb, %pfirst, %pok, %pv<{T}>, %pr<{R}>;
    .reg .b16 %h0, %h1;
    .reg .f32 %d, %dmin, %other, %sum, %keep, %send, %sx0, %sx1, %sq0, %sq1;
    .reg .f32 %acc<{R * T}>, %x<8>, %qv<{8 * R}>, %tt<{4 * R}>;
    .reg .u32 %tix, %warp, %lane, %split, %gpb, %grp, %row0, %rows, %cols, %nblocks, %part;
    .reg .u32 %b, %u0, %u1, %u2, %u3, %u4, %u5, %u6, %w0, %w1, %q, %l, %j, %is, %col;
    .reg .u32 %sc0, %sc1, %m0, %m1, %mbase, %mcount, %ov, %orow;
    .reg .u64 %w, %x, %y, %base, %addr, %xaddr, %stride, %r64, %xb<{T}>, %rb<{R}>;

    ld.param.u64 %w, [pw];
    ld.param.u64 %x, [px];
    ld.param.u64 %y, [py];
    ld.param.u32 %cols, [pcols];
    ld.param.u32 %rows, [prows];
    ld.param.u32 %split, [psplit];
    ld.param.u32 %mcount, [pm];
    mov.u32 %u0, %ctaid.y;
    mul.lo.u32 %mbase, %u0, {T};
"""
    for k in range(T):
        out += f"""    add.u32 %u1, %mbase, {k};
    setp.lt.u32 %pv{k}, %u1, %mcount;
    mul.wide.u32 %addr, %u1, %cols;
    shl.b64 %addr, %addr, 2;
    add.u64 %xb{k}, %x, %addr;
"""
    out += f"""    mov.u32 %tix, %tid.x;
    shr.u32 %warp, %tix, 5;
    and.b32 %lane, %tix, 31;
    mov.u32 %u0, 4;
    div.u32 %gpb, %u0, %split;
    div.u32 %grp, %warp, %split;
    rem.u32 %part, %warp, %split;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %grp, %u0, %gpb, %grp;
    mul.lo.u32 %row0, %grp, {R};
    shr.u32 %nblocks, %cols, 8;
    mul.wide.u32 %stride, %nblocks, 144;
"""
    for r in range(R):
        out += f"""    add.u32 %u1, %row0, {r};
    setp.lt.u32 %pr{r}, %u1, %rows;
    cvt.u64.u32 %r64, %u1;
    mul.lo.u64 %addr, %r64, %stride;
    add.u64 %rb{r}, %w, %addr;
"""
    for a in range(R * T):
        out += f"    mov.f32 %acc{a}, 0f00000000;\n"
    out += f"""    shr.u32 %j, %lane, 3;
    and.b32 %l, %lane, 7;
    shl.b32 %l, %l, 2;
    setp.ge.u32 %phi, %j, 2;
    shl.b32 %is, %j, 1;
    mov.u32 %b, %part;
{name}_loop:
    setp.ge.u32 %p0, %b, %nblocks;
    @%p0 bra {name}_reduce;
    shl.b32 %col, %b, 8;
    shl.b32 %u1, %j, 6;
    add.u32 %col, %col, %u1;
    add.u32 %col, %col, %l;
"""
    # Giai luong tu R hang cua khoi b (giong het q4m).
    for r in range(R):
        out += f"""    @!%pr{r} bra {name}_r{r};
    mul.wide.u32 %addr, %b, 144;
    add.u64 %base, %rb{r}, %addr;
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
"""
        for half in range(2):
            for k in range(4):
                out += f"""    bfe.u32 %u1, %q, {8 * k + 4 * half}, 4;
    cvt.rn.f32.u32 %qv{8 * r + half * 4 + k}, %u1;
"""
        t = [f"%tt{4 * r + i}" for i in range(4)]
        out += f"""    cvt.rn.f32.u32 {t[0]}, %sc0;
    cvt.rn.f32.u32 {t[1]}, %m0;
    cvt.rn.f32.u32 {t[2]}, %sc1;
    cvt.rn.f32.u32 {t[3]}, %m1;
    mul.f32 {t[0]}, {t[0]}, %d;
    mul.f32 {t[1]}, {t[1]}, %dmin;
    mul.f32 {t[2]}, {t[2]}, %d;
    mul.f32 {t[3]}, {t[3]}, %dmin;
    neg.f32 {t[1]}, {t[1]};
    neg.f32 {t[3]}, {t[3]};
{name}_r{r}:
"""
    # Moi vector: nap x, sx mot lan, roi R hang.
    for v in range(T):
        out += f"    @!%pv{v} bra {name}_v{v};\n    mov.u32 %u0, %col;\n"
        out += load_xm(["%x0", "%x1", "%x2", "%x3"], v)
        out += "    add.u32 %u0, %u0, 32;\n"
        out += load_xm(["%x4", "%x5", "%x6", "%x7"], v)
        for half, sx in enumerate(["%sx0", "%sx1"]):
            out += f"    mov.f32 {sx}, 0f00000000;\n"
            for k in range(4):
                out += f"    add.f32 {sx}, {sx}, %x{half * 4 + k};\n"
        for r in range(R):
            a = f"%acc{r * T + v}"
            out += f"    @!%pr{r} bra {name}_v{v}r{r};\n"
            for half, sq in enumerate(["%sq0", "%sq1"]):
                out += f"    mov.f32 {sq}, 0f00000000;\n"
                for k in range(4):
                    out += f"    fma.rn.f32 {sq}, %qv{8 * r + half * 4 + k}, %x{half * 4 + k}, {sq};\n"
            out += f"""    fma.rn.f32 {a}, %tt{4 * r}, %sq0, {a};
    fma.rn.f32 {a}, %tt{4 * r + 1}, %sx0, {a};
    fma.rn.f32 {a}, %tt{4 * r + 2}, %sq1, {a};
    fma.rn.f32 {a}, %tt{4 * r + 3}, %sx1, {a};
{name}_v{v}r{r}:
"""
        out += f"{name}_v{v}:\n"
    out += f"""    add.u32 %b, %b, %split;
    bra {name}_loop;
{name}_reduce:
"""
    # Butterfly chuyen vi: 32 gia tri moi lan -> mot gia tri, lan L giu dau ra L.
    vals = [f"%acc{a}" for a in range(R * T)]
    for off in (16, 8, 4, 2, 1):
        half = len(vals) // 2
        out += f"""    and.b32 %u0, %lane, {off};
    setp.ne.u32 %pb, %u0, 0;
"""
        for i in range(half):
            lo, hi = vals[i], vals[i + half]
            out += f"""    selp.f32 %send, {lo}, {hi}, %pb;
    selp.f32 %keep, {hi}, {lo}, %pb;
    shfl.sync.bfly.b32 %other, %send, {off}, 31, 0xffffffff;
    add.f32 {lo}, %keep, %other;
"""
        vals = vals[:half]
    # Lan L: hang row0 + L / T, vector mbase + L % T.
    out += f"""    mov.u32 %u0, red;
    shl.b32 %u1, %warp, 7;
    add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %lane, 2;
    add.u32 %u0, %u0, %u1;
    st.shared.f32 [%u0], %acc0;
    bar.sync 0;
    setp.eq.u32 %pfirst, %part, 0;
    @!%pfirst bra {name}_done;
    shr.u32 %orow, %lane, {T.bit_length() - 1};
    add.u32 %orow, %orow, %row0;
    and.b32 %ov, %lane, {T - 1};
    add.u32 %ov, %ov, %mbase;
    setp.lt.u32 %pok, %orow, %rows;
    @!%pok bra {name}_done;
    setp.lt.u32 %pok, %ov, %mcount;
    @!%pok bra {name}_done;
    ld.shared.f32 %sum, [%u0];
    mov.u32 %u2, 1;
{name}_sum:
    setp.ge.u32 %pin, %u2, %split;
    @%pin bra {name}_store;
    add.u32 %u0, %u0, 128;
    ld.shared.f32 %other, [%u0];
    add.f32 %sum, %sum, %other;
    add.u32 %u2, %u2, 1;
    bra {name}_sum;
{name}_store:
    mul.wide.u32 %addr, %ov, %rows;
    cvt.u64.u32 %r64, %orow;
    add.u64 %addr, %addr, %r64;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %y, %addr;
    st.global.f32 [%addr], %sum;
{name}_done:
    ret;
}}
"""
    return out
