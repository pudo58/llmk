"""PTX emitters for vectorized bit-exact Q4_K / Q6_K dequantization kernels.

Replaces scalar byte-load / 16-bit-store `dequant` and `mma_deq_grp` in `gemv.ptx` / `moe_group.ptx`:
- 1 warp (32 lanes) per 256-element quant block, 4 warps (128 threads) = 4 blocks per CTA.
- Each lane owns 8 consecutive elements (8*lane .. 8*lane + 7), all sharing a single scale/min
  pair in both Q4_K and Q6_K, and emits one coalesced 128-bit store (`st.global.v4.u32`).
- Q4_K loads the 16-byte header (d, dmin, scales[12]) in one `ld.global.v4.u32` (branchless
  scale/min decode) and 8 bytes of qs in one `ld.global.v2.u32` (requires 16B-aligned src/dst).
- Q6_K uses 2-byte-aligned `ld.global.u16` pairs for ql/qh (safe for 210B stride) and one
  128-bit store. Arithmetic matches `dequant` bit-for-bit (mul then sub, never fused fma).
"""


def _emit_deq_body(lines: list[str], name: str) -> None:
    e = lambda s: lines.append("    " + s)

    # Common output pointer: out = dst + bid * 512 + lane * 16.
    e("shl.b64 %out, %bid, 9;")
    e("shl.b32 %u0, %lane, 4;")
    e("cvt.u64.u32 %u64t, %u0;")
    e("add.u64 %out, %out, %u64t;")
    e("add.u64 %out, %dst, %out;")

    e("setp.eq.u32 %pq6, %kind, 1;")
    e(f"@%pq6 bra {name}_q6;")

    # --- Q4_K: 144 bytes/block (16B aligned when src is 16B aligned) ---
    e("mul.lo.u64 %base, %bid, 144;")
    e("add.u64 %base, %src, %base;")
    e("ld.global.v4.u32 {%h0, %h1, %h2, %h3}, [%base];")
    e("mov.b32 {%f16_0, %f16_1}, %h0;")
    e("cvt.f32.f16 %d, %f16_0;")
    e("cvt.f32.f16 %dmin, %f16_1;")

    # chunk = lane >> 3 (0..3), hi = (lane >> 2) & 1, j = 2*chunk + hi (0..7).
    e("shr.u32 %chunk, %lane, 3;")
    e("shr.u32 %hi, %lane, 2;")
    e("and.b32 %hi, %hi, 1;")
    e("shr.u32 %j, %lane, 2;")
    e("and.b32 %u0, %j, 3;")
    e("shl.b32 %sh, %u0, 3;")

    e("shr.u32 %x1, %h1, %sh;")
    e("and.b32 %x1, %x1, 255;")
    e("shr.u32 %x2, %h2, %sh;")
    e("and.b32 %x2, %x2, 255;")
    e("shr.u32 %x3, %h3, %sh;")
    e("and.b32 %x3, %x3, 255;")

    # Branchless Q4_K scale/min decode matching `dequant` in gemv_scalar.py.
    e("and.b32 %sc_lo, %x1, 63;")
    e("and.b32 %mn_lo, %x2, 63;")
    e("and.b32 %sc_hi, %x3, 15;")
    e("shr.u32 %u0, %x1, 6;")
    e("shl.b32 %u0, %u0, 4;")
    e("or.b32 %sc_hi, %sc_hi, %u0;")
    e("shr.u32 %mn_hi, %x3, 4;")
    e("shr.u32 %u0, %x2, 6;")
    e("shl.b32 %u0, %u0, 4;")
    e("or.b32 %mn_hi, %mn_hi, %u0;")
    e("setp.lt.u32 %plo, %j, 4;")
    e("selp.u32 %sc, %sc_lo, %sc_hi, %plo;")
    e("selp.u32 %mn, %mn_lo, %mn_hi, %plo;")

    e("cvt.rn.f32.u32 %scf, %sc;")
    e("cvt.rn.f32.u32 %mnf, %mn;")
    e("mul.f32 %ds, %d, %scf;")
    e("mul.f32 %sub, %dmin, %mnf;")

    # Load 8 bytes of qs at base + 16 + chunk * 32 + (lane & 3) * 8.
    e("shl.b32 %u0, %chunk, 5;")
    e("and.b32 %u1, %lane, 3;")
    e("shl.b32 %u1, %u1, 3;")
    e("add.u32 %u0, %u0, %u1;")
    e("add.u32 %u0, %u0, 16;")
    e("cvt.u64.u32 %u64t, %u0;")
    e("add.u64 %addr, %base, %u64t;")
    e("ld.global.v2.u32 {%q0, %q1}, [%addr];")

    e("setp.ne.u32 %phi, %hi, 0;")
    e("@%phi shr.u32 %q0, %q0, 4;")
    e("@%phi shr.u32 %q1, %q1, 4;")

    for p in range(4):
        qreg = "%q0" if p < 2 else "%q1"
        sh0 = (p & 1) * 16
        sh1 = sh0 + 8
        if sh0:
            e(f"shr.u32 %u0, {qreg}, {sh0};")
            e("and.b32 %u0, %u0, 15;")
        else:
            e(f"and.b32 %u0, {qreg}, 15;")
        e(f"shr.u32 %u1, {qreg}, {sh1};")
        e("and.b32 %u1, %u1, 15;")
        e("cvt.rn.f32.u32 %f0, %u0;")
        e("cvt.rn.f32.u32 %f1, %u1;")
        e("mul.f32 %w0, %ds, %f0;")
        e("sub.f32 %w0, %w0, %sub;")
        e("mul.f32 %w1, %ds, %f1;")
        e("sub.f32 %w1, %w1, %sub;")
        e(f"cvt.rn.f16x2.f32 %o{p}, %w1, %w0;")

    e("st.global.v4.u32 [%out], {%o0, %o1, %o2, %o3};")
    e("ret;")

    # --- Q6_K: 210 bytes/block (2B aligned) ---
    lines.append(f"{name}_q6:")
    e("mul.lo.u64 %base, %bid, 210;")
    e("add.u64 %base, %src, %base;")
    e("ld.global.b16 %f16_0, [%base+208];")
    e("cvt.f32.f16 %d, %f16_0;")

    # si = lane >> 1 (0..15): all 8 elements share the same signed i8 scale at base + 192 + si.
    e("shr.u32 %u0, %lane, 1;")
    e("add.u32 %u0, %u0, 192;")
    e("cvt.u64.u32 %u64t, %u0;")
    e("add.u64 %addr, %base, %u64t;")
    e("ld.global.s8 %ss, [%addr];")
    e("cvt.rn.f32.s32 %scf, %ss;")
    e("mul.f32 %ds, %d, %scf;")

    # half = lane >> 4, group = (lane >> 2) & 3, l_base = (lane & 3) * 8.
    e("shr.u32 %hi, %lane, 4;")
    e("shr.u32 %j, %lane, 2;")
    e("and.b32 %j, %j, 3;")
    e("and.b32 %u1, %lane, 3;")
    e("shl.b32 %u1, %u1, 3;")

    # ql_ptr = base + half*64 + (group&1)*32 + l_base
    e("shl.b32 %u0, %hi, 6;")
    e("and.b32 %chunk, %j, 1;")
    e("shl.b32 %chunk, %chunk, 5;")
    e("add.u32 %u0, %u0, %chunk;")
    e("add.u32 %u0, %u0, %u1;")
    e("cvt.u64.u32 %u64t, %u0;")
    e("add.u64 %ql_ptr, %base, %u64t;")

    # qh_ptr = base + 128 + half*32 + l_base
    e("shl.b32 %u0, %hi, 5;")
    e("add.u32 %u0, %u0, 128;")
    e("add.u32 %u0, %u0, %u1;")
    e("cvt.u64.u32 %u64t, %u0;")
    e("add.u64 %qh_ptr, %base, %u64t;")

    e("setp.ge.u32 %pgrp, %j, 2;")
    e("shl.b32 %sh, %j, 1;")

    for p in range(4):
        off = f"+{2 * p}" if p else ""
        e(f"ld.global.u16 %q0, [%ql_ptr{off}];")
        e(f"ld.global.u16 %q1, [%qh_ptr{off}];")
        for idx, bsh in ((0, 0), (1, 8)):
            if bsh:
                e(f"shr.u32 %x1, %q0, {bsh};")
                e(f"shr.u32 %x2, %q1, {bsh};")
            else:
                e("mov.u32 %x1, %q0;")
                e("mov.u32 %x2, %q1;")
            e("and.b32 %u0, %x1, 15;")
            e("shr.u32 %u1, %x1, 4;")
            e("and.b32 %u1, %u1, 15;")
            e("selp.u32 %u0, %u1, %u0, %pgrp;")
            e("shr.u32 %u1, %x2, %sh;")
            e("and.b32 %u1, %u1, 3;")
            e("shl.b32 %u1, %u1, 4;")
            e("or.b32 %u0, %u0, %u1;")
            e("sub.s32 %ss, %u0, 32;")
            e("cvt.rn.f32.s32 %f0, %ss;")
            e(f"mul.f32 %w{idx}, %ds, %f0;")
        e(f"cvt.rn.f16x2.f32 %o{p}, %w1, %w0;")

    e("st.global.v4.u32 [%out], {%o0, %o1, %o2, %o3};")
    lines.append(f"{name}_ret:")
    e("ret;")


def gen_dequant_fast(grouped: bool) -> str:
    name = "mma_deq_grp_fast" if grouped else "dequant_fast"
    if grouped:
        params = (
            "    .param .u64 pdst, .param .u64 pmstride,\n"
            + "    "
            + ", ".join(f".param .u64 ps{i}" for i in range(6))
            + ",\n"
            + "    .param .u32 pkinds, .param .u32 pblocks"
        )
        extra_regs = (
            "    .reg .u64 %gs<6>, %mstride, %y64;\n"
            "    .reg .u32 %ty, %kinds;\n"
            "    .reg .pred %py<6>;\n"
        )
    else:
        params = "    .param .u64 psrc, .param .u64 pdst, .param .u32 pkind, .param .u32 pblocks"
        extra_regs = ""

    lines = [
        f"\n// Vectorized bit-exact Q4_K/Q6_K dequant (4 warps=4 blocks/CTA, v4.u32 store, grouped={grouped}).",
        f".visible .entry {name}(",
        params,
        ")",
        "{",
        "    .reg .pred %pq6, %plo, %phi, %pgrp, %pout;",
        "    .reg .b16 %f16_0, %f16_1;",
        "    .reg .b32 %o<4>;",
        "    .reg .f32 %d, %dmin, %scf, %mnf, %ds, %sub, %f0, %f1, %w0, %w1;",
        "    .reg .u32 %tx, %warp, %lane, %bid32, %blocks, %kind;",
        "    .reg .u32 %h<4>, %q0, %q1, %chunk, %hi, %j, %sh, %x1, %x2, %x3;",
        "    .reg .u32 %sc_lo, %mn_lo, %sc_hi, %mn_hi, %sc, %mn, %u0, %u1;",
        "    .reg .s32 %ss;",
        "    .reg .u64 %src, %dst, %bid, %base, %addr, %ql_ptr, %qh_ptr, %out, %u64t;",
    ]
    if extra_regs:
        lines.append(extra_regs.rstrip("\n"))

    e = lambda s: lines.append("    " + s)
    e("ld.param.u32 %blocks, [pblocks];")
    e("mov.u32 %tx, %tid.x;")
    e("shr.u32 %warp, %tx, 5;")
    e("and.b32 %lane, %tx, 31;")
    e("mov.u32 %bid32, %ctaid.x;")
    e("shl.b32 %bid32, %bid32, 2;")
    e("add.u32 %bid32, %bid32, %warp;")
    e("setp.ge.u32 %pout, %bid32, %blocks;")
    e(f"@%pout bra {name}_ret;")
    e("cvt.u64.u32 %bid, %bid32;")

    if grouped:
        for i in range(6):
            e(f"ld.param.u64 %gs{i}, [ps{i}];")
        e("ld.param.u64 %dst, [pdst];")
        e("ld.param.u64 %mstride, [pmstride];")
        e("ld.param.u32 %kinds, [pkinds];")
        e("mov.u32 %ty, %ctaid.y;")
        e("mov.u64 %src, %gs0;")
        for i in range(1, 6):
            e(f"setp.eq.u32 %py{i}, %ty, {i};")
            e(f"@%py{i} mov.u64 %src, %gs{i};")
        e("cvt.u64.u32 %y64, %ty;")
        e("mul.lo.u64 %y64, %y64, %mstride;")
        e("add.u64 %dst, %dst, %y64;")
        e("shr.u32 %kind, %kinds, %ty;")
        e("and.b32 %kind, %kind, 1;")
    else:
        e("ld.param.u64 %src, [psrc];")
        e("ld.param.u64 %dst, [pdst];")
        e("ld.param.u32 %kind, [pkind];")

    _emit_deq_body(lines, name)
    lines.append("}\n")
    return "\n".join(lines)
