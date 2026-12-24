"""Kernel ngắn của lớp MoE và của bước chọn token: nhân cổng, trộn expert, `greedy_tile`."""

SWIGLU = """
.visible .entry swiglu(
    .param .u64 pg,
    .param .u64 pu,
    .param .u64 ph,
    .param .u32 pn
)
{
    .reg .pred %p;
    .reg .f32 %g, %u, %e, %one;
    .reg .u32 %idx, %n, %cta, %tx;
    .reg .u64 %gate, %up, %h, %addr;

    ld.param.u64 %gate, [pg];
    ld.param.u64 %up, [pu];
    ld.param.u64 %h, [ph];
    ld.param.u32 %n, [pn];
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mul.lo.u32 %idx, %cta, 256;
    add.u32 %idx, %idx, %tx;
    setp.ge.u32 %p, %idx, %n;
    @%p bra swiglu_done;
    mov.f32 %one, 0f3f800000;
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %gate, %addr;
    ld.global.f32 %g, [%addr];
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %up, %addr;
    ld.global.f32 %u, [%addr];
    neg.f32 %e, %g;
    mul.f32 %e, %e, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %e, %e;
    add.f32 %e, %e, %one;
    div.rn.f32 %e, %one, %e;
    mul.f32 %g, %g, %e;
    mul.f32 %g, %g, %u;
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %h, %addr;
    st.global.f32 [%addr], %g;
swiglu_done:
    ret;
}
"""

MOE_MIX = """
.visible .entry moe_mix(
    .param .u64 pdown,
    .param .u64 pa,
    .param .u64 py,
    .param .u32 phidden,
    .param .u32 pn
)
{
    .reg .pred %p;
    .reg .f32 %acc, %a, %v;
    .reg .u32 %idx, %n, %hidden, %e, %off, %cta, %tx;
    .reg .u64 %down, %aw, %y, %addr;

    ld.param.u64 %down, [pdown];
    ld.param.u64 %aw, [pa];
    ld.param.u64 %y, [py];
    ld.param.u32 %hidden, [phidden];
    ld.param.u32 %n, [pn];
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mul.lo.u32 %idx, %cta, 256;
    add.u32 %idx, %idx, %tx;
    setp.ge.u32 %p, %idx, %hidden;
    @%p bra moe_mix_done;
    mov.f32 %acc, 0f00000000;
    mov.u32 %e, 0;
moe_mix_loop:
    setp.ge.u32 %p, %e, %n;
    @%p bra moe_mix_store;
    mul.wide.u32 %addr, %e, 4;
    add.u64 %addr, %aw, %addr;
    ld.global.f32 %a, [%addr];
    mul.lo.u32 %off, %e, %hidden;
    add.u32 %off, %off, %idx;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %addr, %down, %addr;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %acc, %a, %v, %acc;
    add.u32 %e, %e, 1;
    bra moe_mix_loop;
moe_mix_store:
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %y, %addr;
    st.global.f32 [%addr], %acc;
moe_mix_done:
    ret;
}
"""

SILU_VEC = """
.visible .entry silu_vec(
    .param .u64 px,
    .param .u32 pn
)
{
    .reg .pred %p;
    .reg .f32 %v, %e, %one;
    .reg .u32 %idx, %n, %cta, %tx;
    .reg .u64 %x, %addr;

    ld.param.u64 %x, [px];
    ld.param.u32 %n, [pn];
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %cta, 128, %tx;
    setp.ge.u32 %p, %idx, %n;
    @%p bra silu_done;
    mov.f32 %one, 0f3f800000;
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %x, %addr;
    ld.global.f32 %v, [%addr];
    neg.f32 %e, %v;
    mul.f32 %e, %e, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %e, %e;
    add.f32 %e, %e, %one;
    div.rn.f32 %v, %v, %e;
    st.global.f32 [%addr], %v;
silu_done:
    ret;
}
"""

GREEDY_TILE = """
// G4: one warp per 1024 logits. Ordered float bits in the high word,
// token ID in the low word (last wins ties). NaN forces host fallback.
.visible .entry greedy_tile(
    .param .u64 scores, .param .u64 winners, .param .u32 count
)
{
    .reg .u64 src, dst, off, key, best, peer;
    .reg .u32 lane, tile, i, n, stop, bits, mask, hi, lo, step;
    .reg .f32 v;
    .reg .pred done, zero, nan, better;
    ld.param.u64 src, [scores];
    ld.param.u64 dst, [winners];
    ld.param.u32 n, [count];
    mov.u32 lane, %tid.x;
    mov.u32 tile, %ctaid.x;
    shl.b32 i, tile, 10;
    add.u32 stop, i, 1024;
    min.u32 stop, stop, n;
    add.u32 i, i, lane;
    mov.u64 best, 0;
GT_LOOP:
    setp.ge.u32 done, i, stop;
    @done bra GT_REDUCE;
    mul.wide.u32 off, i, 4;
    add.u64 off, src, off;
    ld.global.f32 v, [off];
    setp.nan.f32 nan, v, v;
    setp.eq.f32 zero, v, 0f00000000;
    mov.b32 bits, v;
    @zero mov.u32 bits, 0;
    shr.s32 mask, bits, 31;
    or.b32 mask, mask, 0x80000000;
    xor.b32 bits, bits, mask;
    @nan mov.u32 bits, 0xffffffff;
    mov.b64 key, {i, bits};
    setp.gt.u64 better, key, best;
    selp.u64 best, key, best, better;
    add.u32 i, i, 32;
    bra GT_LOOP;
GT_REDUCE:
    mov.u32 step, 16;
GT_SHFL:
    mov.b64 {lo, hi}, best;
    shfl.sync.down.b32 lo, lo, step, 31, 0xffffffff;
    shfl.sync.down.b32 hi, hi, step, 31, 0xffffffff;
    mov.b64 peer, {lo, hi};
    setp.gt.u64 better, peer, best;
    selp.u64 best, peer, best, better;
    shr.u32 step, step, 1;
    setp.ne.u32 done, step, 0;
    @done bra GT_SHFL;
    setp.ne.u32 done, lane, 0;
    @done ret;
    mul.wide.u32 off, tile, 8;
    add.u64 dst, dst, off;
    st.global.u64 [dst], best;
    ret;
}
"""

MOE_GAIN_B = """
// Step A2: y[t * hidden + j] = gain[t] * y[t * hidden + j], rounded like moe_mix with only the
// shared slot non-zero (acc = 0, then one fma). Grid (hidden / 256, tokens), 256 threads.
.visible .entry moe_gain_b(
    .param .u64 py,
    .param .u64 pg,
    .param .u32 phidden
)
{
    .reg .pred %p;
    .reg .f32 %acc, %a, %v;
    .reg .u32 %idx, %hidden, %t, %off;
    .reg .u64 %y, %g, %addr;

    ld.param.u64 %y, [py];
    ld.param.u64 %g, [pg];
    ld.param.u32 %hidden, [phidden];
    mov.u32 %idx, %ctaid.x;
    mul.lo.u32 %idx, %idx, 256;
    mov.u32 %off, %tid.x;
    add.u32 %idx, %idx, %off;
    setp.ge.u32 %p, %idx, %hidden;
    @%p bra moe_gain_done;
    mov.u32 %t, %ctaid.y;
    mul.wide.u32 %addr, %t, 4;
    add.u64 %addr, %g, %addr;
    ld.global.f32 %a, [%addr];
    mul.lo.u32 %off, %t, %hidden;
    add.u32 %off, %off, %idx;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %addr, %y, %addr;
    ld.global.f32 %v, [%addr];
    mov.f32 %acc, 0f00000000;
    fma.rn.f32 %acc, %a, %v, %acc;
    st.global.f32 [%addr], %acc;
moe_gain_done:
    ret;
}
"""
