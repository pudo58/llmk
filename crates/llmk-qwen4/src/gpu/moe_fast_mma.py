"""PTX emitters for bit-exact tiled MoE MMA kernels (cp.async + XOR swizzle + ldmatrix).

Generates:
- mma_gu_t32 / mma_gu_t64:       H = f16(silu(A @ Wg^T) * (A @ Wu^T)), single expert / shared
- mma_gu_grp_t32 / mma_gu_grp_t64: same for grouped 1..=3 hot experts (per-expert M tiles)
- mma_dn_t32 / mma_dn_t64:       out[idx[r]] += wt[r] * (H @ Wd^T)[r]

Every output element accumulates the exact same sequence of mma.sync.aligned.m16n8k16
instructions along increasing K (step 16) and identical SiLU / scatter-FMA epilogue as
`gemv.ptx::{mma_gu, mma_dn}` and `moe_group.ptx::mma_gu_grp`.
"""

BK = 32
ROW_BYTES = BK * 2  # 64 bytes = 4 x 16B chunks


def regs(kind: str, start: int, count: int) -> str:
    return "{" + ",".join(f"%{kind}{i}" for i in range(start, start + count)) + "}"


def _emit_swiz_setup(emit, bm: int, bn: int, wm: int, wn: int, warps_m: int, a_bytes: int, b_bytes: int, two_b: bool) -> None:
    """Emit cooperative cp.async write pointer and warp ldmatrix.x4 read pointers (stage 0)."""
    emit("shr.u32 %cp_r, %tx, 2;")
    emit("and.b32 %cp_c, %tx, 3;")
    emit("shl.b32 %cp_k, %cp_c, 3;")
    emit("shr.u32 %swiz, %cp_r, 1;")
    emit("and.b32 %swiz, %swiz, 3;")
    emit("xor.b32 %swiz, %cp_c, %swiz;")
    emit("shl.b32 %sm_off, %cp_r, 6;")
    emit("shl.b32 %tmp, %swiz, 4;")
    emit("add.u32 %sm_off, %sm_off, %tmp;")
    emit("cvt.u64.u32 %u64t, %sm_off;")
    emit("add.u64 %wr_a, %smem, %u64t;")

    shift_m = warps_m.bit_length() - 1
    emit(f"and.b32 %wm_id, %warp, {warps_m - 1};")
    emit(f"shr.u32 %wn_id, %warp, {shift_m};")
    emit("and.b32 %lm_r, %lane, 15;")
    emit("shr.u32 %lm_c, %lane, 4;")
    emit("shr.u32 %swiz, %lm_r, 1;")
    emit("and.b32 %swiz, %swiz, 3;")
    emit("xor.b32 %swiz, %lm_c, %swiz;")
    emit("shl.b32 %tmp, %swiz, 4;")

    emit(f"mad.lo.u32 %ar, %wm_id, {wm}, %lm_r;")
    emit("shl.b32 %sm_off, %ar, 6;")
    emit("add.u32 %sm_off, %sm_off, %tmp;")
    emit("cvt.u64.u32 %u64t, %sm_off;")
    emit("add.u64 %rd_a, %smem, %u64t;")

    emit(f"mad.lo.u32 %br, %wn_id, {wn}, %lm_r;")
    emit("shl.b32 %sm_off, %br, 6;")
    emit("add.u32 %sm_off, %sm_off, %tmp;")
    emit("cvt.u64.u32 %u64t, %sm_off;")
    emit(f"add.u64 %rd_b, %smem, {a_bytes};")
    emit("add.u64 %rd_b, %rd_b, %u64t;")
    if two_b:
        emit(f"add.u64 %rd_u, %rd_b, {b_bytes};")


def _emit_gu_cp_stage(emit, a_iters: int, b_iters: int, step_bytes: int, a_bytes: int, b_bytes: int) -> None:
    for s in range(a_iters):
        emit(f"cp.async.cg.shared.global [%wr_a+{s * step_bytes}], [%ga_ptr{s}], 16;")
        emit(f"add.u64 %ga_ptr{s}, %ga_ptr{s}, {ROW_BYTES};")
    for s in range(b_iters):
        emit(f"cp.async.cg.shared.global [%wr_a+{a_bytes + s * step_bytes}], [%gg_ptr{s}], 16;")
        emit(f"add.u64 %gg_ptr{s}, %gg_ptr{s}, {ROW_BYTES};")
    for s in range(b_iters):
        emit(f"cp.async.cg.shared.global [%wr_a+{a_bytes + b_bytes + s * step_bytes}], [%gu_ptr{s}], 16;")
        emit(f"add.u64 %gu_ptr{s}, %gu_ptr{s}, {ROW_BYTES};")


def _emit_gu_mma_k32(emit) -> None:
    """Warp 16x32 gate+up MMA over BK=32 (k0 then k16) with ping-pong ldmatrix.x4."""
    mma = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0,%a1,%a2,%a3}, [%rd_a];")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0,%b1,%b2,%b3}, [%rd_b];")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4,%b5,%b6,%b7}, [%rd_u];")

    # k_sub = 0 (k = 0..15)
    emit(f"{mma} {{%g0,%g1,%g2,%g3}},{{%a0,%a1,%a2,%a3}},{{%b0,%b2}},{{%g0,%g1,%g2,%g3}};")
    emit(f"{mma} {{%g4,%g5,%g6,%g7}},{{%a0,%a1,%a2,%a3}},{{%b1,%b3}},{{%g4,%g5,%g6,%g7}};")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0,%b1,%b2,%b3}, [%rd_b+1024];")
    emit(f"{mma} {{%u0,%u1,%u2,%u3}},{{%a0,%a1,%a2,%a3}},{{%b4,%b6}},{{%u0,%u1,%u2,%u3}};")
    emit(f"{mma} {{%u4,%u5,%u6,%u7}},{{%a0,%a1,%a2,%a3}},{{%b5,%b7}},{{%u4,%u5,%u6,%u7}};")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4,%b5,%b6,%b7}, [%rd_u+1024];")
    emit(f"{mma} {{%g8,%g9,%g10,%g11}},{{%a0,%a1,%a2,%a3}},{{%b0,%b2}},{{%g8,%g9,%g10,%g11}};")
    emit(f"{mma} {{%g12,%g13,%g14,%g15}},{{%a0,%a1,%a2,%a3}},{{%b1,%b3}},{{%g12,%g13,%g14,%g15}};")
    emit("xor.b64 %rd_a, %rd_a, 32;")
    emit("xor.b64 %rd_b, %rd_b, 32;")
    emit("xor.b64 %rd_u, %rd_u, 32;")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a4,%a5,%a6,%a7}, [%rd_a];")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0,%b1,%b2,%b3}, [%rd_b];")
    emit(f"{mma} {{%u8,%u9,%u10,%u11}},{{%a0,%a1,%a2,%a3}},{{%b4,%b6}},{{%u8,%u9,%u10,%u11}};")
    emit(f"{mma} {{%u12,%u13,%u14,%u15}},{{%a0,%a1,%a2,%a3}},{{%b5,%b7}},{{%u12,%u13,%u14,%u15}};")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4,%b5,%b6,%b7}, [%rd_u];")

    # k_sub = 1 (k = 16..31)
    emit(f"{mma} {{%g0,%g1,%g2,%g3}},{{%a4,%a5,%a6,%a7}},{{%b0,%b2}},{{%g0,%g1,%g2,%g3}};")
    emit(f"{mma} {{%g4,%g5,%g6,%g7}},{{%a4,%a5,%a6,%a7}},{{%b1,%b3}},{{%g4,%g5,%g6,%g7}};")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0,%b1,%b2,%b3}, [%rd_b+1024];")
    emit(f"{mma} {{%u0,%u1,%u2,%u3}},{{%a4,%a5,%a6,%a7}},{{%b4,%b6}},{{%u0,%u1,%u2,%u3}};")
    emit(f"{mma} {{%u4,%u5,%u6,%u7}},{{%a4,%a5,%a6,%a7}},{{%b5,%b7}},{{%u4,%u5,%u6,%u7}};")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4,%b5,%b6,%b7}, [%rd_u+1024];")
    emit(f"{mma} {{%g8,%g9,%g10,%g11}},{{%a4,%a5,%a6,%a7}},{{%b0,%b2}},{{%g8,%g9,%g10,%g11}};")
    emit(f"{mma} {{%g12,%g13,%g14,%g15}},{{%a4,%a5,%a6,%a7}},{{%b1,%b3}},{{%g12,%g13,%g14,%g15}};")
    emit(f"{mma} {{%u8,%u9,%u10,%u11}},{{%a4,%a5,%a6,%a7}},{{%b4,%b6}},{{%u8,%u9,%u10,%u11}};")
    emit(f"{mma} {{%u12,%u13,%u14,%u15}},{{%a4,%a5,%a6,%a7}},{{%b5,%b7}},{{%u12,%u13,%u14,%u15}};")

    emit("xor.b64 %rd_a, %rd_a, 32;")
    emit("xor.b64 %rd_b, %rd_b, 32;")
    emit("xor.b64 %rd_u, %rd_u, 32;")


def gen_gu_kernel(name: str, bm: int, stages: int, grouped: bool) -> str:
    """Generate tiled mma_gu (single or 3-expert grouped), BN=64, wm=16, wn=32."""
    bn, wm, wn = 64, 16, 32
    assert bm in (32, 64)
    warps_m = bm // wm  # 2 or 4
    warps_n = bn // wn  # 2
    threads = warps_m * warps_n * 32  # 128 or 256
    cp_rows = threads // 4  # 32 or 64
    a_iters = bm // cp_rows  # 1
    b_iters = bn // cp_rows  # 2 or 1
    step_bytes = cp_rows * ROW_BYTES
    a_bytes = bm * ROW_BYTES
    b_bytes = bn * ROW_BYTES
    stage_bytes = a_bytes + 2 * b_bytes
    total_smem = stages * stage_bytes
    assert total_smem <= 49152

    if grouped:
        params = (
            "    .param .u64 pa, .param .u64 pg0, .param .u64 pu0,\n"
            "    .param .u64 pg1, .param .u64 pu1, .param .u64 pg2, .param .u64 pu2,\n"
            "    .param .u64 ph, .param .u32 pk, .param .u32 pn,\n"
            "    .param .u32 pr1, .param .u32 pr2,\n"
            "    .param .u32 pm0, .param .u32 pm1, .param .u32 pm2,\n"
            "    .param .u32 pt1, .param .u32 pt2"
        )
        grp_regs = (
            "    .reg .u64 %gs<3>, %us<3>;\n"
            "    .reg .u32 %ty, %t1, %t2, %loc_t, %r1, %r2, %m0, %m1, %m2, %r_base;\n"
            "    .reg .pred %pj1, %pj2;\n"
        )
    else:
        params = (
            "    .param .u64 pa, .param .u64 pg, .param .u64 pu, .param .u64 ph,\n"
            "    .param .u32 pk, .param .u32 pn, .param .u32 pm"
        )
        grp_regs = ""

    smem_name = f"sm_{name}"
    lines = [
        f"\n// Tiled MoE gate/up+SiLU: CTA {bm}x{bn} (warp 16x32, {threads}t, S={stages}, smem={total_smem}B, grp={grouped}).",
        f".visible .entry {name}(",
        params,
        ")",
        "{",
        f"    .shared .align 128 .b8 {smem_name}[{total_smem}];",
        "    .reg .u64 %A, %G, %U, %H, %smem, %wr_a, %rd_a, %rd_b, %rd_u, %off, %u64t, %cpk64, %c64;",
        f"    .reg .u64 %ga_ptr<{a_iters}>, %gg_ptr<{b_iters}>, %gu_ptr<{b_iters}>;",
        "    .reg .u32 %k, %n, %mend, %m_last, %n_last, %k_steps, %k_load, %k_done, %rd_s;",
        "    .reg .u32 %tx, %warp, %lane, %wm_id, %wn_id, %r_cta, %c_cta, %cp_r, %cp_c, %cp_k;",
        "    .reg .u32 %swiz, %sm_off, %lm_r, %lm_c, %ar, %br, %gi, %ti, %r_out, %c_out, %row_i, %tmp;",
        "    .reg .pred %valid, %pload, %pwrap;",
        "    .reg .b32 %a<8>, %b<8>, %hh;",
        "    .reg .f32 %g<16>, %u<16>, %e, %one;",
    ]
    if grp_regs:
        lines.append(grp_regs.rstrip("\n"))

    emit = lambda s: lines.append("    " + s)
    emit("ld.param.u64 %A, [pa];")
    emit("ld.param.u32 %k, [pk];")
    emit("ld.param.u32 %n, [pn];")
    emit("mov.u32 %tx, %tid.x;")
    emit("shr.u32 %warp, %tx, 5;")
    emit("and.b32 %lane, %tx, 31;")
    emit("mov.u32 %c_cta, %ctaid.x;")
    emit(f"mul.lo.u32 %c_cta, %c_cta, {bn};")

    if grouped:
        for i in range(3):
            emit(f"ld.param.u64 %gs{i}, [pg{i}];")
            emit(f"ld.param.u64 %us{i}, [pu{i}];")
        emit("ld.param.u32 %r1, [pr1];")
        emit("ld.param.u32 %r2, [pr2];")
        emit("ld.param.u32 %m0, [pm0];")
        emit("ld.param.u32 %m1, [pm1];")
        emit("ld.param.u32 %m2, [pm2];")
        emit("ld.param.u32 %t1, [pt1];")
        emit("ld.param.u32 %t2, [pt2];")
        emit("mov.u32 %ty, %ctaid.y;")
        emit("setp.ge.u32 %pj1, %ty, %t1;")
        emit("setp.ge.u32 %pj2, %ty, %t2;")
        emit("mov.u64 %G, %gs0;")
        emit("mov.u64 %U, %us0;")
        emit("mov.u32 %r_base, 0;")
        emit("mov.u32 %mend, %m0;")
        emit("mov.u32 %loc_t, %ty;")
        emit("@%pj1 mov.u64 %G, %gs1;")
        emit("@%pj1 mov.u64 %U, %us1;")
        emit("@%pj1 mov.u32 %r_base, %r1;")
        emit("@%pj1 mov.u32 %mend, %m1;")
        emit("@%pj1 sub.u32 %loc_t, %ty, %t1;")
        emit("@%pj2 mov.u64 %G, %gs2;")
        emit("@%pj2 mov.u64 %U, %us2;")
        emit("@%pj2 mov.u32 %r_base, %r2;")
        emit("@%pj2 mov.u32 %mend, %m2;")
        emit("@%pj2 sub.u32 %loc_t, %ty, %t2;")
        emit(f"mad.lo.u32 %r_cta, %loc_t, {bm}, %r_base;")
    else:
        emit("ld.param.u64 %G, [pg];")
        emit("ld.param.u64 %U, [pu];")
        emit("ld.param.u32 %mend, [pm];")
        emit("mov.u32 %r_cta, %ctaid.y;")
        emit(f"mul.lo.u32 %r_cta, %r_cta, {bm};")

    emit("sub.u32 %m_last, %mend, 1;")
    emit("sub.u32 %n_last, %n, 1;")
    emit(f"mov.u64 %smem, {smem_name};")
    _emit_swiz_setup(emit, bm, bn, wm, wn, warps_m, a_bytes, b_bytes, two_b=True)
    emit("cvt.u64.u32 %cpk64, %cp_k;")

    for s in range(a_iters):
        emit("add.u32 %row_i, %r_cta, %cp_r;")
        if s > 0:
            emit(f"add.u32 %row_i, %row_i, {s * cp_rows};")
        emit("min.u32 %row_i, %row_i, %m_last;")
        emit("mul.wide.u32 %off, %row_i, %k;")
        emit("add.u64 %off, %off, %cpk64;")
        emit("shl.b64 %off, %off, 1;")
        emit(f"add.u64 %ga_ptr{s}, %A, %off;")

    for s in range(b_iters):
        emit("add.u32 %row_i, %c_cta, %cp_r;")
        if s > 0:
            emit(f"add.u32 %row_i, %row_i, {s * cp_rows};")
        emit("min.u32 %row_i, %row_i, %n_last;")
        emit("mul.wide.u32 %off, %row_i, %k;")
        emit("add.u64 %off, %off, %cpk64;")
        emit("shl.b64 %off, %off, 1;")
        emit(f"add.u64 %gg_ptr{s}, %G, %off;")
        emit(f"add.u64 %gu_ptr{s}, %U, %off;")

    for i in range(16):
        emit(f"mov.f32 %g{i}, 0f00000000;")
        emit(f"mov.f32 %u{i}, 0f00000000;")

    emit("shr.u32 %k_steps, %k, 5;")
    emit("mov.u32 %k_load, 0;")
    for s in range(stages - 1):
        lbl = f"{name}_pro_{s}"
        emit("setp.lt.u32 %pload, %k_load, %k_steps;")
        emit(f"@!%pload bra {lbl};")
        _emit_gu_cp_stage(emit, a_iters, b_iters, step_bytes, a_bytes, b_bytes)
        emit("add.u32 %k_load, %k_load, 1;")
        lines.append(f"{lbl}:")
        emit("cp.async.commit_group;")
        emit(f"add.u64 %wr_a, %wr_a, {stage_bytes};")

    emit("mov.u32 %rd_s, 0;")
    emit("mov.u32 %k_done, 0;")
    lines.append(f"{name}_loop:")
    emit(f"cp.async.wait_group {stages - 2};")
    emit("bar.sync 0;")
    emit("setp.lt.u32 %pload, %k_load, %k_steps;")
    emit(f"@!%pload bra {name}_commit;")
    _emit_gu_cp_stage(emit, a_iters, b_iters, step_bytes, a_bytes, b_bytes)
    emit("add.u32 %k_load, %k_load, 1;")
    lines.append(f"{name}_commit:")
    emit("cp.async.commit_group;")

    _emit_gu_mma_k32(emit)

    emit(f"setp.eq.u32 %pwrap, %rd_s, {stages - 1};")
    emit(f"add.u64 %rd_a, %rd_a, {stage_bytes};")
    emit(f"add.u64 %rd_b, %rd_b, {stage_bytes};")
    emit(f"add.u64 %rd_u, %rd_u, {stage_bytes};")
    emit(f"@%pwrap sub.u64 %rd_a, %rd_a, {total_smem};")
    emit(f"@%pwrap sub.u64 %rd_b, %rd_b, {total_smem};")
    emit(f"@%pwrap sub.u64 %rd_u, %rd_u, {total_smem};")
    emit("setp.eq.u32 %pwrap, %rd_s, 0;")
    emit(f"add.u64 %wr_a, %wr_a, {stage_bytes};")
    emit(f"@%pwrap sub.u64 %wr_a, %wr_a, {total_smem};")
    emit("add.u32 %rd_s, %rd_s, 1;")
    emit(f"setp.eq.u32 %pwrap, %rd_s, {stages};")
    emit("@%pwrap mov.u32 %rd_s, 0;")
    emit("add.u32 %k_done, %k_done, 1;")
    emit("setp.lt.u32 %valid, %k_done, %k_steps;")
    emit(f"@%valid bra {name}_loop;")
    emit("cp.async.wait_group 0;")

    # Epilogue: reload params, skip out-of-bounds warp, apply exact SiLU * up, store f16x2.
    emit("ld.param.u64 %H, [ph];")
    emit("ld.param.u32 %n, [pn];")
    emit("mov.u32 %tx, %tid.x;")
    emit("shr.u32 %warp, %tx, 5;")
    emit("and.b32 %lane, %tx, 31;")
    shift_m = warps_m.bit_length() - 1
    emit(f"and.b32 %wm_id, %warp, {warps_m - 1};")
    emit(f"shr.u32 %wn_id, %warp, {shift_m};")
    emit("mov.u32 %c_cta, %ctaid.x;")
    emit(f"mul.lo.u32 %c_cta, %c_cta, {bn};")
    if grouped:
        emit("ld.param.u32 %r1, [pr1];")
        emit("ld.param.u32 %r2, [pr2];")
        emit("ld.param.u32 %m0, [pm0];")
        emit("ld.param.u32 %m1, [pm1];")
        emit("ld.param.u32 %m2, [pm2];")
        emit("ld.param.u32 %t1, [pt1];")
        emit("ld.param.u32 %t2, [pt2];")
        emit("mov.u32 %ty, %ctaid.y;")
        emit("setp.ge.u32 %pj1, %ty, %t1;")
        emit("setp.ge.u32 %pj2, %ty, %t2;")
        emit("mov.u32 %r_base, 0;")
        emit("mov.u32 %mend, %m0;")
        emit("mov.u32 %loc_t, %ty;")
        emit("@%pj1 mov.u32 %r_base, %r1;")
        emit("@%pj1 mov.u32 %mend, %m1;")
        emit("@%pj1 sub.u32 %loc_t, %ty, %t1;")
        emit("@%pj2 mov.u32 %r_base, %r2;")
        emit("@%pj2 mov.u32 %mend, %m2;")
        emit("@%pj2 sub.u32 %loc_t, %ty, %t2;")
        emit(f"mad.lo.u32 %r_cta, %loc_t, {bm}, %r_base;")
    else:
        emit("ld.param.u32 %mend, [pm];")
        emit("mov.u32 %r_cta, %ctaid.y;")
        emit(f"mul.lo.u32 %r_cta, %r_cta, {bm};")

    emit(f"mad.lo.u32 %r_out, %wm_id, {wm}, %r_cta;")
    emit("setp.ge.u32 %valid, %r_out, %mend;")
    emit(f"@%valid bra {name}_ret;")

    emit("mov.f32 %one, 0f3f800000;")
    for i in range(16):
        emit(f"neg.f32 %e, %g{i};")
        emit("mul.f32 %e, %e, 0f3fb8aa3b;")
        emit("ex2.approx.ftz.f32 %e, %e;")
        emit("add.f32 %e, %e, %one;")
        emit("div.rn.f32 %e, %one, %e;")
        emit(f"mul.f32 %g{i}, %g{i}, %e;")
        emit(f"mul.f32 %g{i}, %g{i}, %u{i};")

    emit("shr.u32 %gi, %lane, 2;")
    emit("and.b32 %ti, %lane, 3;")
    emit("shl.b32 %ti, %ti, 1;")
    emit("add.u32 %r_out, %r_out, %gi;")
    emit(f"mad.lo.u32 %c_out, %wn_id, {wn}, %c_cta;")
    emit("add.u32 %c_out, %c_out, %ti;")
    emit("cvt.u64.u32 %c64, %c_out;")

    for ri, r_off in ((0, 0), (1, 8)):
        emit(f"add.u32 %row_i, %r_out, {r_off};")
        emit("mul.wide.u32 %off, %row_i, %n;")
        emit("add.u64 %off, %off, %c64;")
        emit("shl.b64 %off, %off, 1;")
        emit("add.u64 %off, %H, %off;")
        for nj in range(4):
            b = 4 * nj + 2 * ri
            emit(f"cvt.rn.f16x2.f32 %hh, %g{b + 1}, %g{b};")
            emit(f"st.global.b32 [%off+{16 * nj}], %hh;")

    lines.append(f"{name}_ret:")
    emit("ret;")
    lines.append("}\n")
    return "\n".join(lines)


def _emit_dn_cp_stage(emit, a_iters: int, b_iters: int, step_bytes: int, a_bytes: int) -> None:
    for s in range(a_iters):
        emit(f"cp.async.cg.shared.global [%wr_a+{s * step_bytes}], [%ga_ptr{s}], 16;")
        emit(f"add.u64 %ga_ptr{s}, %ga_ptr{s}, {ROW_BYTES};")
    for s in range(b_iters):
        emit(f"cp.async.cg.shared.global [%wr_a+{a_bytes + s * step_bytes}], [%gb_ptr{s}], 16;")
        emit(f"add.u64 %gb_ptr{s}, %gb_ptr{s}, {ROW_BYTES};")


def _emit_dn_mma_k32(emit, mh: int) -> None:
    """Warp (16*mh) x 32 MMA over BK=32 (k0 then k16) with ping-pong ldmatrix.x4."""
    assert mh in (1, 2)
    mma = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
    for mi in range(mh):
        emit(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {regs('a', 4 * mi, 4)}, [%rd_a+{1024 * mi}];")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0,%b1,%b2,%b3}, [%rd_b];")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4,%b5,%b6,%b7}, [%rd_b+1024];")

    a_hi = 4 * mh
    for k_sub in (0, 1):
        a_off = 0 if k_sub == 0 else a_hi
        for p in range(2):
            cur = (p & 1) * 4
            for sub_j, b_lo, b_hi in ((0, cur, cur + 2), (1, cur + 1, cur + 3)):
                nj = 2 * p + sub_j
                for mi in range(mh):
                    v = regs("v", 4 * (mi * 4 + nj), 4)
                    emit(f"{mma} {v},{regs('a', a_off + 4 * mi, 4)},{{%b{b_lo},%b{b_hi}}},{v};")
            if k_sub == 0 and p == 0:
                emit("xor.b64 %rd_a, %rd_a, 32;")
                emit("xor.b64 %rd_b, %rd_b, 32;")
                for mi in range(mh):
                    emit(
                        f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                        f"{regs('a', a_hi + 4 * mi, 4)}, [%rd_a+{1024 * mi}];"
                    )
                emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0,%b1,%b2,%b3}, [%rd_b];")
            elif k_sub == 0 and p == 1:
                emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4,%b5,%b6,%b7}, [%rd_b+1024];")

    emit("xor.b64 %rd_a, %rd_a, 32;")
    emit("xor.b64 %rd_b, %rd_b, 32;")


def gen_dn_kernel(name: str, bm: int, stages: int) -> str:
    """Generate tiled mma_dn scatter-accumulate kernel: BN=64, 4 warps (128t), bm in {32, 64}."""
    bn, wn = 64, 32
    assert bm in (32, 64)
    wm = bm // 2  # 16 or 32
    mh = wm // 16  # 1 or 2
    warps_m, warps_n = 2, 2
    threads = 128
    cp_rows = 32
    a_iters = bm // cp_rows  # 1 or 2
    b_iters = bn // cp_rows  # 2
    step_bytes = cp_rows * ROW_BYTES
    a_bytes = bm * ROW_BYTES
    b_bytes = bn * ROW_BYTES
    stage_bytes = a_bytes + b_bytes
    total_smem = stages * stage_bytes
    n_acc = 16 * mh
    a_regs = 8 * mh

    smem_name = f"sm_{name}"
    lines = [
        f"\n// Tiled MoE down scatter-FMA: CTA {bm}x{bn} (warp {wm}x{wn}, 128t, S={stages}, smem={total_smem}B).",
        f".visible .entry {name}(",
        "    .param .u64 pa, .param .u64 pw, .param .u64 pidx, .param .u64 pwt, .param .u64 pout,",
        "    .param .u32 pk, .param .u32 pn, .param .u32 pm)",
        "{",
        f"    .shared .align 128 .b8 {smem_name}[{total_smem}];",
        "    .reg .u64 %A, %W, %I, %WT, %O, %smem, %wr_a, %rd_a, %rd_b, %off, %u64t, %cpk64, %c64, %orow;",
        f"    .reg .u64 %ga_ptr<{a_iters}>, %gb_ptr<{b_iters}>;",
        "    .reg .u32 %k, %n, %m, %m_last, %n_last, %k_steps, %k_load, %k_done, %rd_s, %tok;",
        "    .reg .u32 %tx, %warp, %lane, %wm_id, %wn_id, %r_cta, %c_cta, %cp_r, %cp_c, %cp_k;",
        "    .reg .u32 %swiz, %sm_off, %lm_r, %lm_c, %ar, %br, %gi, %ti, %r_out, %c_out, %row_i, %tmp;",
        "    .reg .pred %valid, %pload, %pwrap, %skip;",
        f"    .reg .b32 %a<{a_regs}>, %b<8>;",
        f"    .reg .f32 %v<{n_acc}>, %wt, %o0, %o1;",
    ]
    emit = lambda s: lines.append("    " + s)

    emit("ld.param.u64 %A, [pa];")
    emit("ld.param.u64 %W, [pw];")
    emit("ld.param.u32 %k, [pk];")
    emit("ld.param.u32 %n, [pn];")
    emit("ld.param.u32 %m, [pm];")
    emit("mov.u32 %tx, %tid.x;")
    emit("shr.u32 %warp, %tx, 5;")
    emit("and.b32 %lane, %tx, 31;")
    emit("mov.u32 %c_cta, %ctaid.x;")
    emit(f"mul.lo.u32 %c_cta, %c_cta, {bn};")
    emit("mov.u32 %r_cta, %ctaid.y;")
    emit(f"mul.lo.u32 %r_cta, %r_cta, {bm};")
    emit("sub.u32 %m_last, %m, 1;")
    emit("sub.u32 %n_last, %n, 1;")
    emit(f"mov.u64 %smem, {smem_name};")
    _emit_swiz_setup(emit, bm, bn, wm, wn, warps_m, a_bytes, b_bytes, two_b=False)
    emit("cvt.u64.u32 %cpk64, %cp_k;")

    for s in range(a_iters):
        emit("add.u32 %row_i, %r_cta, %cp_r;")
        if s > 0:
            emit(f"add.u32 %row_i, %row_i, {s * cp_rows};")
        emit("min.u32 %row_i, %row_i, %m_last;")
        emit("mul.wide.u32 %off, %row_i, %k;")
        emit("add.u64 %off, %off, %cpk64;")
        emit("shl.b64 %off, %off, 1;")
        emit(f"add.u64 %ga_ptr{s}, %A, %off;")

    for s in range(b_iters):
        emit("add.u32 %row_i, %c_cta, %cp_r;")
        if s > 0:
            emit(f"add.u32 %row_i, %row_i, {s * cp_rows};")
        emit("min.u32 %row_i, %row_i, %n_last;")
        emit("mul.wide.u32 %off, %row_i, %k;")
        emit("add.u64 %off, %off, %cpk64;")
        emit("shl.b64 %off, %off, 1;")
        emit(f"add.u64 %gb_ptr{s}, %W, %off;")

    for i in range(n_acc):
        emit(f"mov.f32 %v{i}, 0f00000000;")

    emit("shr.u32 %k_steps, %k, 5;")
    emit("mov.u32 %k_load, 0;")
    for s in range(stages - 1):
        lbl = f"{name}_pro_{s}"
        emit("setp.lt.u32 %pload, %k_load, %k_steps;")
        emit(f"@!%pload bra {lbl};")
        _emit_dn_cp_stage(emit, a_iters, b_iters, step_bytes, a_bytes)
        emit("add.u32 %k_load, %k_load, 1;")
        lines.append(f"{lbl}:")
        emit("cp.async.commit_group;")
        emit(f"add.u64 %wr_a, %wr_a, {stage_bytes};")

    emit("mov.u32 %rd_s, 0;")
    emit("mov.u32 %k_done, 0;")
    lines.append(f"{name}_loop:")
    emit(f"cp.async.wait_group {stages - 2};")
    emit("bar.sync 0;")
    emit("setp.lt.u32 %pload, %k_load, %k_steps;")
    emit(f"@!%pload bra {name}_commit;")
    _emit_dn_cp_stage(emit, a_iters, b_iters, step_bytes, a_bytes)
    emit("add.u32 %k_load, %k_load, 1;")
    lines.append(f"{name}_commit:")
    emit("cp.async.commit_group;")

    _emit_dn_mma_k32(emit, mh)

    emit(f"setp.eq.u32 %pwrap, %rd_s, {stages - 1};")
    emit(f"add.u64 %rd_a, %rd_a, {stage_bytes};")
    emit(f"add.u64 %rd_b, %rd_b, {stage_bytes};")
    emit(f"@%pwrap sub.u64 %rd_a, %rd_a, {total_smem};")
    emit(f"@%pwrap sub.u64 %rd_b, %rd_b, {total_smem};")
    emit("setp.eq.u32 %pwrap, %rd_s, 0;")
    emit(f"add.u64 %wr_a, %wr_a, {stage_bytes};")
    emit(f"@%pwrap sub.u64 %wr_a, %wr_a, {total_smem};")
    emit("add.u32 %rd_s, %rd_s, 1;")
    emit(f"setp.eq.u32 %pwrap, %rd_s, {stages};")
    emit("@%pwrap mov.u32 %rd_s, 0;")
    emit("add.u32 %k_done, %k_done, 1;")
    emit("setp.lt.u32 %valid, %k_done, %k_steps;")
    emit(f"@%valid bra {name}_loop;")
    emit("cp.async.wait_group 0;")

    # Epilogue: scatter-accumulate out[idx[row], c..c+31] += wt[row] * y[row, c..c+31].
    emit("ld.param.u64 %I, [pidx];")
    emit("ld.param.u64 %WT, [pwt];")
    emit("ld.param.u64 %O, [pout];")
    emit("ld.param.u32 %n, [pn];")
    emit("ld.param.u32 %m, [pm];")
    emit("mov.u32 %tx, %tid.x;")
    emit("shr.u32 %warp, %tx, 5;")
    emit("and.b32 %lane, %tx, 31;")
    emit("and.b32 %wm_id, %warp, 1;")
    emit("shr.u32 %wn_id, %warp, 1;")
    emit("mov.u32 %c_cta, %ctaid.x;")
    emit(f"mul.lo.u32 %c_cta, %c_cta, {bn};")
    emit("mov.u32 %r_cta, %ctaid.y;")
    emit(f"mul.lo.u32 %r_cta, %r_cta, {bm};")
    emit("shr.u32 %gi, %lane, 2;")
    emit("and.b32 %ti, %lane, 3;")
    emit("shl.b32 %ti, %ti, 1;")
    emit(f"mad.lo.u32 %r_out, %wm_id, {wm}, %r_cta;")
    emit("add.u32 %r_out, %r_out, %gi;")
    emit(f"mad.lo.u32 %c_out, %wn_id, {wn}, %c_cta;")
    emit("add.u32 %c_out, %c_out, %ti;")
    emit("cvt.u64.u32 %c64, %c_out;")

    for ri in range(2 * mh):
        mi = ri // 2
        sub = ri % 2
        emit(f"add.u32 %row_i, %r_out, {8 * ri};")
        emit("setp.ge.u32 %skip, %row_i, %m;")
        emit(f"@%skip bra {name}_skip{ri};")
        emit("mul.wide.u32 %off, %row_i, 4;")
        emit("add.u64 %u64t, %I, %off;")
        emit("ld.global.u32 %tok, [%u64t];")
        emit("add.u64 %u64t, %WT, %off;")
        emit("ld.global.f32 %wt, [%u64t];")
        emit("mul.wide.u32 %orow, %tok, %n;")
        emit("add.u64 %orow, %orow, %c64;")
        emit("shl.b64 %orow, %orow, 2;")
        emit("add.u64 %orow, %O, %orow;")
        for nj in range(4):
            b = 4 * (mi * 4 + nj) + 2 * sub
            off = 32 * nj
            emit(f"ld.global.v2.f32 {{%o0, %o1}}, [%orow+{off}];")
            emit(f"fma.rn.f32 %o0, %wt, %v{b}, %o0;")
            emit(f"fma.rn.f32 %o1, %wt, %v{b + 1}, %o1;")
            emit(f"st.global.v2.f32 [%orow+{off}], {{%o0, %o1}};")
        lines.append(f"{name}_skip{ri}:")

    emit("ret;")
    lines.append("}\n")
    return "\n".join(lines)
