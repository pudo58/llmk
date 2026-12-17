"""Generate proj_tile.ptx: tiled shared-memory cp.async + ldmatrix MMA projection kernels.

Bit-for-bit identical to mma_proj / mma_proj_wide (prefill.ptx) and mma_proj_acc /
mma_proj_splitk (hc_split.ptx): every output element accumulates the exact same sequence
of mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 instructions along increasing K (step 16),
with identical FP32 epilogue (plain, fma acc, or split-K partial store).

Techniques (published standard GPU GEMM design):
  - Multi-stage asynchronous global->shared pipeline via cp.async.cg.shared.global (Ampere/Ada
    PTX 7.5 ISA, sm_80+).
  - XOR bank-conflict-free shared memory swizzle for 64B (BK=32 f16) rows:
    swiz_c = c ^ ((r >> 1) & 3), zero bank conflicts on both 128-bit cp.async writes and
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 reads; advancing k0->k16 is an in-place XOR 32.
  - Register-lean K-loop: rotating shared pointers + reloading epilogue params after loop
    keeps live registers well below 128/thread for 2 CTAs/SM occupancy on sm_89.
  - Register-level ping-pong fragment prefetching between ldmatrix.x4 and mma.sync.

Run: python -B crates/llmk-decoder/src/gpu/gen_proj_tile.py
"""

from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
OUT_PTX = HERE / "proj_tile.ptx"

BK = 32
ROW_BYTES = BK * 2  # 64 bytes = 4 x 16B chunks

SPECIAL_REGS = {
    "%tid.x", "%tid.y", "%tid.z",
    "%ctaid.x", "%ctaid.y", "%ctaid.z",
    "%ntid.x", "%ntid.y", "%ntid.z",
    "%nctaid.x", "%nctaid.y", "%nctaid.z",
}


def regs(kind: str, start: int, count: int) -> str:
    return "{" + ",".join(f"%{kind}{i}" for i in range(start, start + count)) + "}"


def emit_cp_async_stage(
    emit,
    a_iters: int,
    b_iters: int,
    step_bytes: int,
    a_stage_bytes: int,
) -> None:
    """Emit cooperative cp.async.cg 16B loads into [%wr_a + off] and advance global ptrs."""
    for s in range(a_iters):
        off = s * step_bytes
        emit(f"cp.async.cg.shared.global [%wr_a+{off}], [%ga_ptr{s}], 16;")
        emit(f"add.u64 %ga_ptr{s}, %ga_ptr{s}, {ROW_BYTES};")
    for s in range(b_iters):
        off = a_stage_bytes + s * step_bytes
        emit(f"cp.async.cg.shared.global [%wr_a+{off}], [%gb_ptr{s}], 16;")
        emit(f"add.u64 %gb_ptr{s}, %gb_ptr{s}, {ROW_BYTES};")


def emit_mma_k32_a_fixed(emit, mh: int, nw: int) -> None:
    """Compute one BK=32 tile (k0 then k16) with A bank-buffered (%a0..15) and B ping-pong (%b0..7).

    Flips %rd_a and %rd_b in-place by XOR 32 between k0 and k16, then restores them.
    """
    assert mh == 2 and nw in (4, 8)
    np = nw // 2
    for mi in range(mh):
        emit(
            f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
            f"{regs('a', 4 * mi, 4)}, [%rd_a+{1024 * mi}];"
        )
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0,%b1,%b2,%b3}, [%rd_b+0];")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4,%b5,%b6,%b7}, [%rd_b+1024];")

    # k_sub = 0 (k = 0..15)
    for p in range(np):
        cur = (p & 1) * 4
        for sub_j, b_lo, b_hi in ((0, cur, cur + 2), (1, cur + 1, cur + 3)):
            nj = 2 * p + sub_j
            for mi in range(mh):
                v = regs("v", 4 * (mi * nw + nj), 4)
                emit(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    f"{v},{regs('a', 4 * mi, 4)},{{%b{b_lo},%b{b_hi}}},{v};"
                )
        if p + 2 < np:
            emit(
                f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                f"{regs('b', cur, 4)}, [%rd_b+{1024 * (p + 2)}];"
            )
        elif p == np - 2:
            # All k_sub=0 ldmatrix loads have been issued; flip in-place to k_sub=1.
            emit("xor.b64 %rd_a, %rd_a, 32;")
            emit("xor.b64 %rd_b, %rd_b, 32;")
            for mi in range(mh):
                emit(
                    f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                    f"{regs('a', 8 + 4 * mi, 4)}, [%rd_a+{1024 * mi}];"
                )
            emit(
                f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                f"{regs('b', cur, 4)}, [%rd_b+0];"
            )
        else:
            emit(
                f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                f"{regs('b', cur, 4)}, [%rd_b+1024];"
            )

    # k_sub = 1 (k = 16..31)
    for p in range(np):
        cur = (p & 1) * 4
        for sub_j, b_lo, b_hi in ((0, cur, cur + 2), (1, cur + 1, cur + 3)):
            nj = 2 * p + sub_j
            for mi in range(mh):
                v = regs("v", 4 * (mi * nw + nj), 4)
                emit(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    f"{v},{regs('a', 8 + 4 * mi, 4)},{{%b{b_lo},%b{b_hi}}},{v};"
                )
        if p + 2 < np:
            emit(
                f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                f"{regs('b', cur, 4)}, [%rd_b+{1024 * (p + 2)}];"
            )

    # Restore %rd_a and %rd_b to k_sub=0 before stage advance.
    emit("xor.b64 %rd_a, %rd_a, 32;")
    emit("xor.b64 %rd_b, %rd_b, 32;")


def emit_mma_k32_b_fixed(emit, mh: int, nw: int) -> None:
    """Compute one BK=32 tile (k0 then k16) with B bank-buffered (%b0..15) and A ping-pong (%a0..7)."""
    assert mh == 4 and nw == 4
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0,%b1,%b2,%b3}, [%rd_b+0];")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b4,%b5,%b6,%b7}, [%rd_b+1024];")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0,%a1,%a2,%a3}, [%rd_a+0];")
    emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a4,%a5,%a6,%a7}, [%rd_a+1024];")

    # k_sub = 0 (k = 0..15)
    for mi in range(mh):
        cur = (mi & 1) * 4
        for p in range(2):
            bo = 4 * p
            for sub_j, b_lo, b_hi in ((0, bo, bo + 2), (1, bo + 1, bo + 3)):
                nj = 2 * p + sub_j
                v = regs("v", 4 * (mi * nw + nj), 4)
                emit(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    f"{v},{regs('a', cur, 4)},{{%b{b_lo},%b{b_hi}}},{v};"
                )
        if mi + 2 < mh:
            emit(
                f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                f"{regs('a', cur, 4)}, [%rd_a+{1024 * (mi + 2)}];"
            )
        elif mi == mh - 2:
            emit("xor.b64 %rd_a, %rd_a, 32;")
            emit("xor.b64 %rd_b, %rd_b, 32;")
            emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b8,%b9,%b10,%b11}, [%rd_b+0];")
            emit("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b12,%b13,%b14,%b15}, [%rd_b+1024];")
            emit(
                f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                f"{regs('a', cur, 4)}, [%rd_a+0];"
            )
        else:
            emit(
                f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                f"{regs('a', cur, 4)}, [%rd_a+1024];"
            )

    # k_sub = 1 (k = 16..31)
    for mi in range(mh):
        cur = (mi & 1) * 4
        for p in range(2):
            bo = 8 + 4 * p
            for sub_j, b_lo, b_hi in ((0, bo, bo + 2), (1, bo + 1, bo + 3)):
                nj = 2 * p + sub_j
                v = regs("v", 4 * (mi * nw + nj), 4)
                emit(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    f"{v},{regs('a', cur, 4)},{{%b{b_lo},%b{b_hi}}},{v};"
                )
        if mi + 2 < mh:
            emit(
                f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                f"{regs('a', cur, 4)}, [%rd_a+{1024 * (mi + 2)}];"
            )

    emit("xor.b64 %rd_a, %rd_a, 32;")
    emit("xor.b64 %rd_b, %rd_b, 32;")


def gen_kernel(
    name: str,
    bm: int,
    bn: int,
    wm: int,
    wn: int,
    stages: int,
    mode: str,
) -> str:
    """Generate one tiled MMA projection kernel."""
    assert mode in ("plain", "acc", "splitk")
    assert bm % wm == 0 and bn % wn == 0
    assert wm % 16 == 0 and wn % 16 == 0
    assert stages >= 2
    warps_m = bm // wm
    warps_n = bn // wn
    n_warps = warps_m * warps_n
    threads = n_warps * 32
    assert threads in (128, 256)
    cp_rows = threads // 4
    assert bm % cp_rows == 0 and bn % cp_rows == 0
    a_iters = bm // cp_rows
    b_iters = bn // cp_rows
    step_bytes = cp_rows * ROW_BYTES

    a_stage_bytes = bm * ROW_BYTES
    b_stage_bytes = bn * ROW_BYTES
    stage_bytes = a_stage_bytes + b_stage_bytes
    total_smem = stages * stage_bytes
    assert total_smem <= 49152, f"{name}: smem {total_smem} exceeds 48 KiB static limit"

    mh = wm // 16
    nw = wn // 8
    n_acc = 4 * mh * nw
    if mh == 2:
        a_regs, b_regs = 16, 8
    else:
        assert mh == 4 and nw == 4
        a_regs, b_regs = 8, 16

    if mode == "plain":
        param_tail = ""
    elif mode == "acc":
        param_tail = ", .param .f32 palpha"
    else:
        param_tail = ", .param .u32 pk_seg"

    out_param = "ppart" if mode == "splitk" else "py"
    extra_f32 = f",%alpha,%o<{2 * nw}>" if mode == "acc" else ""
    extra_u32 = ",%kseg,%s_cta,%k0" if mode == "splitk" else ""
    extra_u64 = ",%mn64,%soff" if mode == "splitk" else ""

    smem_name = f"sm_{name}"
    lines = [
        f"\n// CTA {bm}x{bn} (warp {wm}x{wn}, {threads} threads, BK={BK}, S={stages}, smem={total_smem}B, mode={mode}).",
        f".visible .entry {name}(",
        f"    .param .u64 px, .param .u64 pw, .param .u64 {out_param},",
        f"    .param .u32 pm, .param .u32 pn, .param .u32 pk{param_tail})",
        "{",
        f"    .shared .align 128 .b8 {smem_name}[{total_smem}];",
        f"    .reg .u64 %x,%w,%y,%smem,%wr_a,%rd_a,%rd_b,%off,%u64t,%k0_cpk64,%c64{extra_u64};",
        f"    .reg .u64 %ga_ptr<{a_iters}>,%gb_ptr<{b_iters}>;",
        f"    .reg .u32 %m,%n,%k,%klen,%k_steps,%k_load,%k_done,%rd_s,%m_last,%n_last;",
        f"    .reg .u32 %tx,%warp,%lane,%wm_id,%wn_id,%r_cta,%c_cta,%cp_r,%cp_c,%cp_k;",
        f"    .reg .u32 %swiz,%sm_off,%lm_r,%lm_c,%ar,%br,%g,%p,%r_out,%c_out,%row_i,%tmp{extra_u32};",
        f"    .reg .pred %valid,%pload,%pwrap;",
        f"    .reg .b32 %a<{a_regs}>,%b<{b_regs}>;",
        f"    .reg .f32 %v<{n_acc}>{extra_f32};",
    ]
    emit = lambda s: lines.append("    " + s)

    # Load only inputs needed for setup + K-loop; epilogue reloads py/pm/pn/palpha after loop.
    emit("ld.param.u64 %x, [px];")
    emit("ld.param.u64 %w, [pw];")
    emit("ld.param.u32 %m, [pm];")
    emit("ld.param.u32 %n, [pn];")
    emit("ld.param.u32 %k, [pk];")
    if mode == "splitk":
        emit("ld.param.u32 %kseg, [pk_seg];")

    emit("mov.u32 %tx, %tid.x;")
    emit("shr.u32 %warp, %tx, 5;")
    emit("and.b32 %lane, %tx, 31;")
    emit("mov.u32 %r_cta, %ctaid.x;")
    emit("mov.u32 %c_cta, %ctaid.y;")
    emit(f"mul.lo.u32 %r_cta, %r_cta, {bm};")
    emit(f"mul.lo.u32 %c_cta, %c_cta, {bn};")
    emit("sub.u32 %m_last, %m, 1;")
    emit("sub.u32 %n_last, %n, 1;")
    if mode == "splitk":
        emit("mov.u32 %s_cta, %ctaid.z;")
        emit("mul.lo.u32 %k0, %s_cta, %kseg;")
        emit("mov.u32 %klen, %kseg;")
    else:
        emit("mov.u32 %klen, %k;")

    emit(f"mov.u64 %smem, {smem_name};")

    # Cooperative cp.async write pointer (stage 0).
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

    # Global pointers for A (clamped to m_last) and B (clamped to n_last).
    if mode == "splitk":
        emit("add.u32 %tmp, %k0, %cp_k;")
        emit("cvt.u64.u32 %k0_cpk64, %tmp;")
    else:
        emit("cvt.u64.u32 %k0_cpk64, %cp_k;")

    for s in range(a_iters):
        emit("add.u32 %row_i, %r_cta, %cp_r;")
        if s > 0:
            emit(f"add.u32 %row_i, %row_i, {s * cp_rows};")
        emit("min.u32 %row_i, %row_i, %m_last;")
        emit("mul.wide.u32 %off, %row_i, %k;")
        emit("add.u64 %off, %off, %k0_cpk64;")
        emit("shl.b64 %off, %off, 1;")
        emit(f"add.u64 %ga_ptr{s}, %x, %off;")

    for s in range(b_iters):
        emit("add.u32 %row_i, %c_cta, %cp_r;")
        if s > 0:
            emit(f"add.u32 %row_i, %row_i, {s * cp_rows};")
        emit("min.u32 %row_i, %row_i, %n_last;")
        emit("mul.wide.u32 %off, %row_i, %k;")
        emit("add.u64 %off, %off, %k0_cpk64;")
        emit("shl.b64 %off, %off, 1;")
        emit(f"add.u64 %gb_ptr{s}, %w, %off;")

    # Warp ldmatrix.x4 shared read pointers (stage 0, k_sub = 0).
    if warps_m == 1:
        emit("mov.u32 %wm_id, 0;")
        emit("mov.u32 %wn_id, %warp;")
    else:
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
    emit(f"add.u64 %rd_b, %smem, {a_stage_bytes};")
    emit("add.u64 %rd_b, %rd_b, %u64t;")

    for i in range(n_acc):
        emit(f"mov.f32 %v{i}, 0f00000000;")

    # Pipeline prologue: issue (stages - 1) stages, advancing %wr_a to stage (stages - 1).
    emit("shr.u32 %k_steps, %klen, 5;")
    emit("mov.u32 %k_load, 0;")
    for s in range(stages - 1):
        lbl = f"{name}_pro_{s}"
        emit("setp.lt.u32 %pload, %k_load, %k_steps;")
        emit(f"@!%pload bra {lbl};")
        emit_cp_async_stage(emit, a_iters, b_iters, step_bytes, a_stage_bytes)
        emit("add.u32 %k_load, %k_load, 1;")
        lines.append(f"{lbl}:")
        emit("cp.async.commit_group;")
        emit(f"add.u64 %wr_a, %wr_a, {stage_bytes};")

    emit("mov.u32 %rd_s, 0;")
    emit("mov.u32 %k_done, 0;")

    # Main K-loop: live regs = accumulators + frags + ga/gb ptrs + rd_a/rd_b/wr_a + rd_s/k_*.
    lines.append(f"{name}_loop:")
    emit(f"cp.async.wait_group {stages - 2};")
    emit("bar.sync 0;")
    emit("setp.lt.u32 %pload, %k_load, %k_steps;")
    emit(f"@!%pload bra {name}_commit;")
    emit_cp_async_stage(emit, a_iters, b_iters, step_bytes, a_stage_bytes)
    emit("add.u32 %k_load, %k_load, 1;")
    lines.append(f"{name}_commit:")
    emit("cp.async.commit_group;")

    if mh == 2:
        emit_mma_k32_a_fixed(emit, mh, nw)
    else:
        emit_mma_k32_b_fixed(emit, mh, nw)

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

    # Epilogue: reload params and coordinates so none stayed live across the K-loop.
    emit(f"ld.param.u64 %y, [{out_param}];")
    emit("ld.param.u32 %m, [pm];")
    emit("ld.param.u32 %n, [pn];")
    if mode == "acc":
        emit("ld.param.f32 %alpha, [palpha];")
    elif mode == "splitk":
        emit("mov.u32 %s_cta, %ctaid.z;")
        emit("mul.wide.u32 %mn64, %m, %n;")
        emit("cvt.u64.u32 %u64t, %s_cta;")
        emit("mul.lo.u64 %soff, %u64t, %mn64;")
        emit("shl.b64 %soff, %soff, 2;")
        emit("add.u64 %y, %y, %soff;")

    emit("mov.u32 %tx, %tid.x;")
    emit("shr.u32 %warp, %tx, 5;")
    emit("and.b32 %lane, %tx, 31;")
    emit("mov.u32 %r_cta, %ctaid.x;")
    emit("mov.u32 %c_cta, %ctaid.y;")
    emit(f"mul.lo.u32 %r_cta, %r_cta, {bm};")
    emit(f"mul.lo.u32 %c_cta, %c_cta, {bn};")
    if warps_m == 1:
        emit("mov.u32 %wm_id, 0;")
        emit("mov.u32 %wn_id, %warp;")
    else:
        shift_m = warps_m.bit_length() - 1
        emit(f"and.b32 %wm_id, %warp, {warps_m - 1};")
        emit(f"shr.u32 %wn_id, %warp, {shift_m};")
    emit("shr.u32 %g, %lane, 2;")
    emit("and.b32 %p, %lane, 3;")
    emit("shl.b32 %p, %p, 1;")
    emit(f"mad.lo.u32 %r_out, %wm_id, {wm}, %r_cta;")
    emit("add.u32 %r_out, %r_out, %g;")
    emit(f"mad.lo.u32 %c_out, %wn_id, {wn}, %c_cta;")
    emit("add.u32 %c_out, %c_out, %p;")
    emit("cvt.u64.u32 %c64, %c_out;")

    for ri in range(2 * mh):
        mi = ri // 2
        sub = ri % 2
        emit(f"add.u32 %row_i, %r_out, {8 * ri};")
        emit("setp.lt.u32 %valid, %row_i, %m;")
        if mode == "acc":
            emit(f"@!%valid bra {name}_skip{ri};")
        emit("mul.wide.u32 %off, %row_i, %n;")
        emit("add.u64 %off, %off, %c64;")
        emit("shl.b64 %off, %off, 2;")
        emit("add.u64 %off, %off, %y;")
        if mode == "acc":
            for nj in range(nw):
                emit(f"ld.global.v2.f32 {{%o{2 * nj},%o{2 * nj + 1}}}, [%off+{32 * nj}];")
            for nj in range(nw):
                b = 4 * (mi * nw + nj) + 2 * sub
                emit(f"fma.rn.f32 %o{2 * nj}, %alpha, %v{b}, %o{2 * nj};")
                emit(f"fma.rn.f32 %o{2 * nj + 1}, %alpha, %v{b + 1}, %o{2 * nj + 1};")
                emit(f"st.global.v2.f32 [%off+{32 * nj}], {{%o{2 * nj},%o{2 * nj + 1}}};")
            lines.append(f"{name}_skip{ri}:")
        else:
            for nj in range(nw):
                b = 4 * (mi * nw + nj) + 2 * sub
                emit(f"@%valid st.global.v2.f32 [%off+{32 * nj}], {{%v{b},%v{b + 1}}};")

    lines.append("    ret;")
    lines.append("}")
    return "\n".join(lines) + "\n"


KERNELS = [
    # (name, bm, bn, wm, wn, stages, mode)
    ("mma_proj_t64", 64, 64, 32, 32, 3, "plain"),
    ("mma_proj_t128", 128, 128, 32, 64, 3, "plain"),
    ("mma_proj_acc_t64", 64, 64, 32, 32, 3, "acc"),
    ("mma_proj_splitk_t64", 64, 64, 32, 32, 3, "splitk"),
]


def verify_ptx(text: str, expected: list[str]) -> None:
    """Static checks on generated PTX: ASCII, LF, declared regs/params/labels/shared."""
    assert text.isascii(), "PTX must be pure ASCII"
    assert "\r" not in text, "PTX must use LF line endings"
    entries = re.split(r"(?=\.visible \.entry )", text)
    found = []
    for chunk in entries:
        if not chunk.startswith(".visible .entry "):
            continue
        m = re.match(r"\.visible \.entry (\w+)\(([^)]*)\)\s*\{(.*?)\n\}", chunk, re.S)
        assert m, f"malformed entry header:\n{chunk[:200]}"
        name, param_str, body = m.groups()
        found.append(name)
        params = set(re.findall(r"\.param\s+\.\w+\s+(\w+)", param_str))
        declared_regs = set()
        labels = set()
        for raw_line in body.splitlines():
            line = raw_line.split("//", 1)[0].strip()
            if not line:
                continue
            if line.endswith(":"):
                lbl = line[:-1].strip()
                assert lbl not in labels, f"{name}: duplicate label {lbl}"
                labels.add(lbl)
                continue
            assert line.endswith(";"), f"{name}: missing semicolon: {line}"
            if line.startswith(".shared "):
                continue
            if line.startswith(".reg "):
                rest = re.sub(r"^\.reg\s+\.\w+\s+", "", line[:-1])
                for item in rest.split(","):
                    item = item.strip()
                    vm = re.match(r"(%\w+)<(\d+)>$", item)
                    if vm:
                        base, cnt = vm.group(1), int(vm.group(2))
                        for idx in range(cnt):
                            declared_regs.add(f"{base}{idx}")
                    else:
                        declared_regs.add(item)
                continue
            for pm in re.findall(r"ld\.param\.\w+\s+%\w+\s*,\s*\[(\w+)\]", line):
                assert pm in params, f"{name}: undeclared param {pm}"
            for bm_lbl in re.findall(r"\bbra\s+(\w+)\s*;", line):
                assert bm_lbl in labels or f"\n{bm_lbl}:" in body, f"{name}: missing label {bm_lbl}"
            for rm in re.findall(r"%[a-zA-Z0-9_.]+", line):
                assert rm in declared_regs or rm in SPECIAL_REGS, (
                    f"{name}: undeclared reg {rm} in: {line}"
                )
    assert found == expected, f"unexpected entries: {found} != {expected}"


def main() -> None:
    header = (
        "// Generated by gen_proj_tile.py. Do not edit by hand.\n"
        "// Tiled shared-memory cp.async + ldmatrix MMA projection kernels (bit-exact with\n"
        "// mma_proj / mma_proj_wide / mma_proj_acc / mma_proj_splitk).\n"
    )
    parts = [header] + [gen_kernel(*spec) for spec in KERNELS]
    output = "".join(parts)
    verify_ptx(output, [spec[0] for spec in KERNELS])
    OUT_PTX.write_bytes(output.encode("ascii"))
    print(f"wrote {OUT_PTX.name}: {len(output)} bytes, {output.count(chr(10))} lines")


if __name__ == "__main__":
    main()
