"""Generate recur_fast.ptx: bit-exact fast DeltaNet prefill recurrence kernel.

Key idea (sub-warp 2-channel K-resident + 3-stage cp.async token staging):
- Original delta.ptx::recur_rows assigns 32 threads (1 warp) to 1 value channel j
  (4 state elements/thread), issuing 10 shfl.sync.bfly and 5 global loads per
  (head, j, t).
- Each value channel's butterfly reduction tree (bfly 16 -> 8 -> 4 -> 2 -> 1)
  is strictly commutative in IEEE-754 f32. Assigning 4 threads per sub-warp
  (8 quads/thread, matching original lanes l + 4*q) performs bfly 16 -> 8 -> 4
  locally in registers and only 2 shfl.sync.bfly (2, 1) per dot product,
  preserving every mul/fma and pairwise addition bit-for-bit.
- Each 4-thread sub-warp owns 2 value channels (64 state regs) and keeps all 32
  floats of K in registers across both passes while ping-ponging Q via 8 regs,
  cutting LDS.128 pressure by 3x vs 1-channel streaming and interleaving
  shuffles across the 2 channels.
- Launch: grid=128 CTAs x 64 threads (2 warps/CTA, 32 channels/CTA, 4096 total),
  3-stage cp.async.cg/ca ring buffer staging B=4 tokens per chunk (13,440 B smem).

Run: python -B crates/llmk-decoder/src/gpu/gen_recur_fast.py
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_PTX = HERE / "recur_fast.ptx"

S4_SEQ = [
    (0, "d0", []),
    (4, "dt", [("add", "d0", "d0", "dt")]),
    (2, "d1", []),
    (6, "dt", [("add", "d1", "d1", "dt"), ("add", "d0", "d0", "d1")]),
    (1, "d1", []),
    (5, "dt", [("add", "d1", "d1", "dt")]),
    (3, "d2", []),
    (7, "dt", [("add", "d2", "d2", "dt"), ("add", "d1", "d1", "d2"), ("dot", "d0", "d1")]),
]


def dreg(ci, name):
    return "%dt" if name == "dt" else f"%d{ci * 3 + int(name[1])}"


def emit_quad_dot(lines, dst_reg, vec_prefix, c_base, v_base=0):
    """Exact per-quad dot matching recur_rows: mul c0*v0 + 3x fma.rn.f32."""
    e = lambda s: lines.append("    " + s)
    c0, c1, c2, c3 = (f"%c{c_base + i}" for i in range(4))
    v0, v1, v2, v3 = (f"%{vec_prefix}{v_base + i}" for i in range(4))
    e(f"mul.f32 {dst_reg}, {c0}, {v0};")
    e(f"fma.rn.f32 {dst_reg}, {c1}, {v1}, {dst_reg};")
    e(f"fma.rn.f32 {dst_reg}, {c2}, {v2}, {dst_reg};")
    e(f"fma.rn.f32 {dst_reg}, {c3}, {v3}, {dst_reg};")


def emit_post(e, post, ci, d_slot=None):
    slot = ci if d_slot is None else d_slot
    for op in post:
        if op[0] == "add":
            e(f"add.f32 {dreg(slot, op[1])}, {dreg(slot, op[2])}, {dreg(slot, op[3])};")
        else:
            e(f"add.f32 %dot{ci}, {dreg(slot, op[1])}, {dreg(slot, op[2])};")


def emit_chunk_load(lines, name, batch_b, ch, threads, dst64_reg, t_load_reg):
    """Emit cooperative cp.async for batch_b tokens + commit."""
    qk_reps = (64 * batch_b) // threads
    step_b = batch_b // qk_reps
    v_off = 1024 * batch_b
    g_off = v_off + batch_b * ch * 4
    qk_step = 16384 * batch_b
    g_step = 256 * batch_b
    e = lambda s: lines.append("    " + s)

    e(f"mov.u64 {dst64_reg}, sm_{name};")
    e("cvt.u64.u32 %u64t, %wr_off;")
    e(f"add.u64 {dst64_reg}, {dst64_reg}, %u64t;")

    # Q/K cooperative loader: 4 tokens x 64 vec4 = 256 loads across 64 threads (4 loads/thread).
    e("cvt.u64.u32 %u64t, %qk_dst_off;")
    e(f"add.u64 %u64t, {dst64_reg}, %u64t;")
    for rep in range(qk_reps):
        rb = rep * step_b
        e(f"add.u32 %u0, {t_load_reg}, %b_qk;")
        if rb:
            e(f"add.u32 %u0, %u0, {rb};")
        e("setp.lt.u32 %pl, %u0, %m;")
        if rb:
            e(f"add.u64 %u64s, %qk_src, {rb * 16384};")
            src = "%u64s"
        else:
            src = "%qk_src"
        dst_off = f"+{rep * threads * 16}" if rep else ""
        e(f"@%pl cp.async.cg.shared.global [%u64t{dst_off}], [{src}], 16;")
    e(f"add.u64 %qk_src, %qk_src, {qk_step};")

    # V cooperative loader: batch_b * (ch / 4) = 32 threads load 4 tokens x 32 floats.
    e(f"add.u32 %u0, {t_load_reg}, %b_v;")
    e("setp.lt.u32 %pl, %u0, %m;")
    e("and.pred %pl, %pl, %p_vtx;")
    e("cvt.u64.u32 %u64t, %v_dst_off;")
    e(f"add.u64 %u64t, {dst64_reg}, %u64t;")
    e(f"@%pl cp.async.cg.shared.global [%u64t+{v_off}], [%v_src], 16;")
    e(f"add.u64 %v_src, %v_src, {qk_step};")

    # G (gv, beta) loader: 2 * batch_b = 8 threads load 4 tokens x 2 floats via cp.async.ca.
    e(f"add.u32 %u0, {t_load_reg}, %b_g;")
    e("setp.lt.u32 %pl, %u0, %m;")
    e("and.pred %pl, %pl, %p_gtx;")
    e("cvt.u64.u32 %u64t, %g_dst_off;")
    e(f"add.u64 %u64t, {dst64_reg}, %u64t;")
    e(f"@%pl cp.async.ca.shared.global [%u64t+{g_off}], [%g_src], 4;")
    e(f"add.u64 %g_src, %g_src, {g_step};")

    e("cp.async.commit_group;")
    e(f"add.u32 {t_load_reg}, {t_load_reg}, {batch_b};")


def emit_step(lines, batch_b, ch, slot_b, n_ch, n_sub):
    """Emit one bit-exact DeltaNet recurrence step (sub=4, n_ch=2, K kept in %k<32>)."""
    e = lambda s: lines.append("    " + s)
    q_stride = 64
    v_off = 1024 * batch_b
    g_off = v_off + batch_b * ch * 4
    qk_base = slot_b * 1024
    v_base = v_off + slot_b * ch * 4
    g_base = g_off + slot_b * 8

    e(f"add.u32 %sm_p, %sm_rd, {g_base};")
    e("ld.shared.f32 %gv, [%sm_p];")
    e("ld.shared.f32 %beta, [%sm_p+4];")
    e(f"add.u32 %sm_q, %sm_qk_rd, {qk_base};")
    e("add.u32 %sm_k, %sm_q, 512;")

    # Load all 8 quads of K once into %k0..31 and reuse across both channels and both passes.
    for q in range(8):
        e(f"ld.shared.v4.f32 {{%k{4*q},%k{4*q+1},%k{4*q+2},%k{4*q+3}}}, [%sm_k+{q * q_stride}];")
    e("mul.f32 %decay, %gv, 0f3fb8aa3b;")
    e("ex2.approx.ftz.f32 %decay, %decay;")
    for ci in range(n_ch):
        cb0 = ci * 32
        for i in range(32):
            e(f"mul.f32 %c{cb0+i}, %c{cb0+i}, %decay;")
        for q_idx, dst, post in S4_SEQ:
            emit_quad_dot(lines, dreg(0, dst), "k", cb0 + 4 * q_idx, 4 * q_idx)
            emit_post(e, post, ci, d_slot=0)

    # Preload Q quads 0 and 4 behind the shuffles.
    e("ld.shared.v4.f32 {%q0,%q1,%q2,%q3}, [%sm_q];")
    e("ld.shared.v4.f32 {%q4,%q5,%q6,%q7}, [%sm_q+256];")
    for sh in (2, 1):
        for ci in range(n_ch):
            e(f"shfl.sync.bfly.b32 %other, %dot{ci}, {sh}, 31, 0xffffffff;")
            e(f"add.f32 %dot{ci}, %dot{ci}, %other;")

    e(f"add.u32 %sm_p, %sm_v_rd, {v_base};")
    for ci in range(n_ch):
        off = f"+{ci * n_sub * 4}" if ci else ""
        e(f"ld.shared.f32 %vv, [%sm_p{off}];")
        e(f"sub.f32 %dj{ci}, %vv, %dot{ci};")
        e(f"mul.f32 %dj{ci}, %dj{ci}, %beta;")

    # Pass 2: update both channels from register-resident K, dot with ping-ponged Q.
    for idx, (q_idx, dst, post) in enumerate(S4_SEQ):
        qb = 0 if (idx & 1) == 0 else 4
        for ci in range(n_ch):
            cb = ci * 32 + 4 * q_idx
            for i in range(4):
                e(f"fma.rn.f32 %c{cb+i}, %k{4*q_idx+i}, %dj{ci}, %c{cb+i};")
        for ci in range(n_ch):
            cb = ci * 32 + 4 * q_idx
            emit_quad_dot(lines, dreg(ci, dst), "q", cb, qb)
            emit_post(e, post, ci)
        if idx + 2 < len(S4_SEQ):
            nq2 = S4_SEQ[idx + 2][0]
            e(f"ld.shared.v4.f32 {{%q{qb},%q{qb+1},%q{qb+2},%q{qb+3}}}, [%sm_q+{nq2 * q_stride}];")

    for sh in (2, 1):
        for ci in range(n_ch):
            e(f"shfl.sync.bfly.b32 %other, %dot{ci}, {sh}, 31, 0xffffffff;")
            e(f"add.f32 %dot{ci}, %dot{ci}, %other;")
    for ci in range(n_ch):
        off = f"+{ci * n_sub * 4}" if ci else ""
        e(f"mul.f32 %dot{ci}, %dot{ci}, %scale;")
        e(f"@%plane0 st.global.f32 [%ob{off}], %dot{ci};")
    e("add.u64 %ob, %ob, 16384;")


def gen_kernel(name="recur_rows_fast"):
    sub, n_ch, ch, batch_b = 4, 2, 32, 4
    n_sub = ch // n_ch  # 16 sub-warps/CTA
    threads = sub * n_sub  # 64 threads/CTA (2 warps)
    n_v4 = ch // 4  # 8 vec4/token
    v_threads = batch_b * n_v4  # 32
    g_threads = 2 * batch_b  # 8
    g_tx0 = v_threads  # 32
    raw_stage = 1024 * batch_b + batch_b * ch * 4 + 8 * batch_b  # 4640B
    stage_bytes = ((raw_stage + 127) // 128) * 128  # 4736B
    smem_bytes = 3 * stage_bytes  # 14208B
    ch_shift = ch.bit_length() - 1  # 5
    v_b_shift = n_v4.bit_length() - 1  # 3
    q_stride = 64

    lines = [
        f"// DeltaNet prefill recurrence: sub={sub}, n_ch={n_ch}, threads={threads}, ch={ch}/CTA, "
        f"grid={4096 // ch}, B={batch_b}, keep_k=True, S=3, smem={smem_bytes}B.",
        f".visible .entry {name}(",
        "    .param .u64 ps, .param .u64 pq, .param .u64 pv, .param .u64 pg,",
        "    .param .u64 po, .param .u32 pm)",
        "{",
        f"    .shared .align 128 .b8 sm_{name}[{smem_bytes}];",
        "    .reg .pred %p, %pl, %pw, %plane0, %p_vtx, %p_gtx;",
        "    .reg .f32 %c<64>, %k<32>, %q<8>, %d<6>, %dt, %dot<2>, %dj<2>, %gv, %beta, %decay, %vv, %other, %scale, %inv;",
        "    .reg .u32 %tx, %cta, %j0, %j, %head, %qk_h, %sub_id, %sub_lane, %m, %t_cur, %t_load;",
        "    .reg .u32 %rd_off, %wr_off, %sm0, %sm_rd, %sm_qk_rd, %sm_v_rd, %sm_q, %sm_k, %sm_p;",
        "    .reg .u32 %b_qk, %b_v, %b_g, %qk_dst_off, %v_dst_off, %g_dst_off, %u0, %u1;",
        "    .reg .u64 %srow, %ob, %qk_src, %v_src, %g_src, %dst64, %u64t, %u64s;",
    ]
    e = lambda s: lines.append("    " + s)

    e("ld.param.u32 %m, [pm];")
    e("setp.eq.u32 %p, %m, 0;")
    e(f"@%p bra {name}_ret;")

    e("mov.u32 %tx, %tid.x;")
    e("mov.u32 %cta, %ctaid.x;")
    e(f"shl.b32 %j0, %cta, {ch_shift};")
    e("shr.u32 %head, %j0, 7;")
    e("and.b32 %qk_h, %head, 15;")
    e("shr.u32 %sub_id, %tx, 2;")
    e("and.b32 %sub_lane, %tx, 3;")
    e("setp.eq.u32 %plane0, %sub_lane, 0;")
    e("add.u32 %j, %j0, %sub_id;")

    # Load initial state from ps for both channels owned by this sub-warp.
    e("ld.param.u64 %srow, [ps];")
    e("mul.wide.u32 %u64t, %j, 512;")
    e("add.u64 %srow, %srow, %u64t;")
    e("mul.wide.u32 %u64t, %sub_lane, 16;")
    e("add.u64 %srow, %srow, %u64t;")
    for ci in range(n_ch):
        c_off = ci * 32
        b_off = ci * n_sub * 512
        for q in range(8):
            base = c_off + 4 * q
            e(f"ld.global.v4.f32 {{%c{base},%c{base+1},%c{base+2},%c{base+3}}}, [%srow+{b_off + q * q_stride}];")

    # Output pointer ob = po + j * 4.
    e("ld.param.u64 %ob, [po];")
    e("mul.wide.u32 %u64t, %j, 4;")
    e("add.u64 %ob, %ob, %u64t;")

    # Cooperative Q/K loader setup (64 threads load 1 token per rep x 4 reps).
    e("ld.param.u64 %qk_src, [pq];")
    e("mul.wide.u32 %u64t, %qk_h, 512;")
    e("add.u64 %qk_src, %qk_src, %u64t;")
    e("mov.u32 %b_qk, 0;")
    e("shr.u32 %u0, %tx, 5;")
    e("mul.wide.u32 %u64t, %u0, 8192;")
    e("add.u64 %qk_src, %qk_src, %u64t;")
    e("and.b32 %u1, %tx, 31;")
    e("mul.wide.u32 %u64t, %u1, 16;")
    e("add.u64 %qk_src, %qk_src, %u64t;")
    e("shl.b32 %qk_dst_off, %tx, 4;")

    # Cooperative V loader setup (tx < 32).
    e(f"setp.lt.u32 %p_vtx, %tx, {v_threads};")
    e(f"shr.u32 %b_v, %tx, {v_b_shift};")
    e(f"and.b32 %b_v, %b_v, {batch_b - 1};")
    e(f"and.b32 %u0, %tx, {n_v4 - 1};")
    e("ld.param.u64 %v_src, [pv];")
    e("mul.wide.u32 %u64t, %j0, 4;")
    e("add.u64 %v_src, %v_src, %u64t;")
    e("mul.wide.u32 %u64t, %b_v, 16384;")
    e("add.u64 %v_src, %v_src, %u64t;")
    e("mul.wide.u32 %u64t, %u0, 16;")
    e("add.u64 %v_src, %v_src, %u64t;")
    e(f"and.b32 %u1, %tx, {v_threads - 1};")
    e("shl.b32 %v_dst_off, %u1, 4;")

    # Cooperative G (gv, beta) loader setup (tx in 32..39).
    e(f"sub.u32 %u0, %tx, {g_tx0};")
    e(f"setp.lt.u32 %p_gtx, %u0, {g_threads};")
    e(f"and.b32 %u0, %u0, {g_threads - 1};")
    e("shr.u32 %b_g, %u0, 1;")
    e("and.b32 %u1, %u0, 1;")
    e("ld.param.u64 %g_src, [pg];")
    e("mul.wide.u32 %u64t, %head, 4;")
    e("add.u64 %g_src, %g_src, %u64t;")
    e("mul.wide.u32 %u64t, %b_g, 256;")
    e("add.u64 %g_src, %g_src, %u64t;")
    e("mul.wide.u32 %u64t, %u1, 128;")
    e("add.u64 %g_src, %g_src, %u64t;")
    e("shl.b32 %g_dst_off, %u0, 2;")

    e("sqrt.rn.f32 %inv, 0f43000000;")
    e("div.rn.f32 %scale, 0f3f800000, %inv;")
    e(f"mov.u32 %sm0, sm_{name};")

    # Prologue: prefetch chunk 0 -> stage 0, chunk 1 -> stage 1.
    e("mov.u32 %t_load, 0;")
    e("mov.u32 %wr_off, 0;")
    emit_chunk_load(lines, name, batch_b, ch, threads, "%dst64", "%t_load")
    e(f"mov.u32 %wr_off, {stage_bytes};")
    emit_chunk_load(lines, name, batch_b, ch, threads, "%dst64", "%t_load")

    e("mov.u32 %t_cur, 0;")
    e("mov.u32 %rd_off, 0;")
    e(f"mov.u32 %wr_off, {2 * stage_bytes};")

    lines.append(f"{name}_loop:")
    e("cp.async.wait_group 1;")
    e("bar.sync 0;")
    emit_chunk_load(lines, name, batch_b, ch, threads, "%dst64", "%t_load")
    e(f"add.u32 %wr_off, %wr_off, {stage_bytes};")
    e(f"setp.eq.u32 %pw, %wr_off, {3 * stage_bytes};")
    e("selp.u32 %wr_off, 0, %wr_off, %pw;")

    e("add.u32 %sm_rd, %sm0, %rd_off;")
    e("shl.b32 %u0, %sub_lane, 4;")
    e("add.u32 %sm_qk_rd, %sm_rd, %u0;")
    e("shl.b32 %u0, %sub_id, 2;")
    e("add.u32 %sm_v_rd, %sm_rd, %u0;")

    emit_step(lines, batch_b, ch, 0, n_ch, n_sub)
    for b in range(1, batch_b):
        e(f"add.u32 %u0, %t_cur, {b};")
        e("setp.ge.u32 %p, %u0, %m;")
        e(f"@%p bra {name}_after_b;")
        emit_step(lines, batch_b, ch, b, n_ch, n_sub)
    lines.append(f"{name}_after_b:")

    e(f"add.u32 %rd_off, %rd_off, {stage_bytes};")
    e(f"setp.eq.u32 %pw, %rd_off, {3 * stage_bytes};")
    e("selp.u32 %rd_off, 0, %rd_off, %pw;")
    e(f"add.u32 %t_cur, %t_cur, {batch_b};")
    e("setp.lt.u32 %p, %t_cur, %m;")
    e(f"@%p bra {name}_loop;")

    e("cp.async.wait_group 0;")

    e("ld.param.u64 %srow, [ps];")
    e("mul.wide.u32 %u64t, %j, 512;")
    e("add.u64 %srow, %srow, %u64t;")
    e("mul.wide.u32 %u64t, %sub_lane, 16;")
    e("add.u64 %srow, %srow, %u64t;")
    for ci in range(n_ch):
        c_off = ci * 32
        b_off = ci * n_sub * 512
        for q in range(8):
            base = c_off + 4 * q
            e(f"st.global.v4.f32 [%srow+{b_off + q * q_stride}], {{%c{base},%c{base+1},%c{base+2},%c{base+3}}};")

    lines.append(f"{name}_ret:")
    e("ret;")
    lines.append("}\n")
    return "\n".join(lines)


def main():
    header = (
        "// Generated by gen_recur_fast.py. Do not edit by hand.\n"
        "// Bit-exact sub-warp DeltaNet prefill recurrence with 3-stage cp.async.\n\n"
    )
    text = header + gen_kernel("recur_rows_fast")
    text.encode("ascii")
    OUT_PTX.write_bytes(text.replace("\r\n", "\n").encode("ascii"))
    print(f"Wrote {OUT_PTX.name}: {len(text)} bytes, {text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
