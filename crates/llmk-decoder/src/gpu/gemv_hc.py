"""Hyper-connection của `qwen4exp` cho một token: chuẩn hoá, trộn và cộng lại các luồng residual.

Bản cho cả lô nằm ở `gemv_hc_batch.py`.
"""

RMS_ROWS = """
// One block per HC stream. 256 threads. out = x * rsqrt(mean(x^2)+eps) * weight.
.visible .entry rms_rows(
    .param .u64 pin,
    .param .u64 pw,
    .param .u64 pout,
    .param .u32 plen,
    .param .f32 peps
)
{
    .reg .pred %p;
    .reg .f32 %sum, %v, %w, %eps, %inv, %scale, %one;
    .reg .u32 %tx, %len, %i, %stride, %row, %off, %sm0;
    .reg .u64 %in, %wt, %out, %addr, %basein, %basew, %baseout;
    .shared .align 4 .b8 sm[1024];

    mov.u32 %tx, %tid.x;
    mov.u32 %row, %ctaid.x;
    mov.u32 %sm0, sm;
    ld.param.u32 %len, [plen];
    ld.param.f32 %eps, [peps];
    ld.param.u64 %in, [pin];
    ld.param.u64 %wt, [pw];
    ld.param.u64 %out, [pout];
    mul.lo.u32 %off, %row, %len;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %basein, %in, %addr;
    add.u64 %basew, %wt, %addr;
    add.u64 %baseout, %out, %addr;
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, %tx;
rms_sum:
    setp.ge.u32 %p, %i, %len;
    @%p bra rms_red;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %basein, %addr;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %sum, %v, %v, %sum;
    add.u32 %i, %i, 256;
    bra rms_sum;
rms_red:
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    st.shared.f32 [%off], %sum;
    bar.sync 0;
    mov.u32 %stride, 128;
rms_tree:
    setp.eq.u32 %p, %stride, 0;
    @%p bra rms_scale;
    setp.ge.u32 %p, %tx, %stride;
    @%p bra rms_skip;
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    ld.shared.f32 %sum, [%off];
    mul.lo.u32 %i, %stride, 4;
    add.u32 %i, %off, %i;
    ld.shared.f32 %v, [%i];
    add.f32 %sum, %sum, %v;
    st.shared.f32 [%off], %sum;
rms_skip:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra rms_tree;
rms_scale:
    ld.shared.f32 %sum, [%sm0];
    cvt.rn.f32.u32 %v, %len;
    div.rn.f32 %sum, %sum, %v;
    add.f32 %sum, %sum, %eps;
    sqrt.rn.f32 %inv, %sum;
    mov.f32 %one, 0f3f800000;
    div.rn.f32 %scale, %one, %inv;
    mov.u32 %i, %tx;
rms_write:
    setp.ge.u32 %p, %i, %len;
    @%p bra rms_done;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %basein, %addr;
    ld.global.f32 %v, [%addr];
    mul.f32 %v, %v, %scale;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %basew, %addr;
    ld.global.f32 %w, [%addr];
    mul.f32 %v, %v, %w;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %baseout, %addr;
    st.global.f32 [%addr], %v;
    add.u32 %i, %i, 256;
    bra rms_write;
rms_done:
    ret;
}
"""

SCALE_SILU = """
.visible .entry scale_silu(
    .param .u64 py,
    .param .u32 pn,
    .param .u32 prank,
    .param .f32 pscale
)
{
    .reg .pred %p;
    .reg .f32 %v, %scale, %e, %one;
    .reg .u32 %idx, %n, %rank, %cta, %tx;
    .reg .u64 %y, %addr;

    ld.param.u64 %y, [py];
    ld.param.u32 %n, [pn];
    ld.param.u32 %rank, [prank];
    ld.param.f32 %scale, [pscale];
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mul.lo.u32 %idx, %cta, 256;
    add.u32 %idx, %idx, %tx;
    setp.ge.u32 %p, %idx, %n;
    @%p bra scale_done;
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %y, %addr;
    ld.global.f32 %v, [%addr];
    mul.f32 %v, %v, %scale;
    setp.ge.u32 %p, %idx, %rank;
    @%p bra scale_store;
    mov.f32 %one, 0f3f800000;
    neg.f32 %e, %v;
    mul.f32 %e, %e, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %e, %e;
    add.f32 %e, %e, %one;
    div.rn.f32 %e, %one, %e;
    mul.f32 %v, %v, %e;
scale_store:
    st.global.f32 [%addr], %v;
scale_done:
    ret;
}
"""

MIX_SIG = """
.visible .entry mix_sig(
    .param .u64 pxn,
    .param .u64 pgate,
    .param .u64 pout,
    .param .u32 phidden,
    .param .u32 phc,
    .param .f32 pscale
)
{
    .reg .pred %p;
    .reg .f32 %acc, %v, %e, %one, %scale;
    .reg .u32 %idx, %hidden, %hc, %s, %off, %cta, %tx;
    .reg .u64 %xn, %gate, %out, %addr;

    ld.param.u64 %xn, [pxn];
    ld.param.u64 %gate, [pgate];
    ld.param.u64 %out, [pout];
    ld.param.u32 %hidden, [phidden];
    ld.param.u32 %hc, [phc];
    ld.param.f32 %scale, [pscale];
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mul.lo.u32 %idx, %cta, 256;
    add.u32 %idx, %idx, %tx;
    setp.ge.u32 %p, %idx, %hidden;
    @%p bra mix_done;
    mov.f32 %one, 0f3f800000;
    mov.f32 %acc, 0f00000000;
    mov.u32 %s, 0;
mix_loop:
    setp.ge.u32 %p, %s, %hc;
    @%p bra mix_store;
    mul.lo.u32 %off, %s, %hidden;
    add.u32 %off, %off, %idx;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %addr, %gate, %addr;
    ld.global.f32 %v, [%addr];
    neg.f32 %e, %v;
    mul.f32 %e, %e, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %e, %e;
    add.f32 %e, %e, %one;
    div.rn.f32 %e, %one, %e;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %addr, %xn, %addr;
    ld.global.f32 %v, [%addr];
    mul.f32 %v, %v, %e;
    add.f32 %acc, %acc, %v;
    add.u32 %s, %s, 1;
    bra mix_loop;
mix_store:
    mul.f32 %acc, %acc, %scale;
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %out, %addr;
    st.global.f32 [%addr], %acc;
mix_done:
    ret;
}
"""

HC_COMBINE = """
// R[s*hidden+i] += (src[i] (+ extra[i])) * gain[s], idx = s*hidden+i < total.
// add, mul, add each rounded separately (no fma) so the result is bit-identical to hc::combine on the CPU.
.visible .entry hc_combine(
    .param .u64 pres,
    .param .u64 psrc,
    .param .u64 pextra,
    .param .u64 pgain,
    .param .u32 phidden,
    .param .u32 ptotal
)
{
    .reg .pred %p, %q;
    .reg .f32 %v, %e, %g, %r;
    .reg .u32 %idx, %total, %hidden, %s, %i, %cta, %tx;
    .reg .u64 %res, %src, %extra, %gain, %a;

    ld.param.u64 %res, [pres];
    ld.param.u64 %src, [psrc];
    ld.param.u64 %extra, [pextra];
    ld.param.u64 %gain, [pgain];
    ld.param.u32 %hidden, [phidden];
    ld.param.u32 %total, [ptotal];
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %cta, 128, %tx;
    setp.ge.u32 %p, %idx, %total;
    @%p bra comb_done;
    div.u32 %s, %idx, %hidden;
    rem.u32 %i, %idx, %hidden;
    mul.wide.u32 %a, %i, 4;
    add.u64 %a, %src, %a;
    ld.global.f32 %v, [%a];
    setp.eq.u64 %q, %extra, 0;
    @%q bra comb_scale;
    mul.wide.u32 %a, %i, 4;
    add.u64 %a, %extra, %a;
    ld.global.f32 %e, [%a];
    add.rn.f32 %v, %v, %e;
comb_scale:
    mul.wide.u32 %a, %s, 4;
    add.u64 %a, %gain, %a;
    ld.global.f32 %g, [%a];
    mul.rn.f32 %v, %v, %g;
    mul.wide.u32 %a, %idx, 4;
    add.u64 %a, %res, %a;
    ld.global.f32 %r, [%a];
    add.rn.f32 %r, %r, %v;
    st.global.f32 [%a], %r;
comb_done:
    ret;
}
"""

COMB_RMS = """
// L8: hc_combine of the previous block fused into the next HC rms. One block per
// stream row s: R[s,i] += (src[i] + extra[i]) * gain[s] (add.rn/mul.rn like
// hc_combine), then exactly rms_rows on the updated row (same thread mapping).
.visible .entry comb_rms(
    .param .u64 psrc,
    .param .u64 pextra,
    .param .u64 pgain,
    .param .u64 pin,
    .param .u64 pw,
    .param .u64 pout,
    .param .u32 plen,
    .param .f32 peps
)
{
    .reg .pred %p, %hasx;
    .reg .f32 %cg, %ce, %cr;
    .reg .u64 %csrc, %cext, %cgain, %ca;
    .reg .f32 %sum, %v, %w, %eps, %inv, %scale, %one;
    .reg .u32 %tx, %len, %i, %stride, %row, %off, %sm0;
    .reg .u64 %in, %wt, %out, %addr, %basein, %basew, %baseout;
    .shared .align 4 .b8 sm[1024];

    mov.u32 %tx, %tid.x;
    mov.u32 %row, %ctaid.x;
    mov.u32 %sm0, sm;
    ld.param.u32 %len, [plen];
    ld.param.f32 %eps, [peps];
    ld.param.u64 %in, [pin];
    ld.param.u64 %wt, [pw];
    ld.param.u64 %out, [pout];
    mul.lo.u32 %off, %row, %len;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %basein, %in, %addr;
    add.u64 %basew, %wt, %addr;
    add.u64 %baseout, %out, %addr;
    ld.param.u64 %csrc, [psrc];
    ld.param.u64 %cext, [pextra];
    ld.param.u64 %cgain, [pgain];
    setp.ne.u64 %hasx, %cext, 0;
    mul.wide.u32 %ca, %row, 4;
    add.u64 %ca, %cgain, %ca;
    ld.global.f32 %cg, [%ca];
    mov.u32 %i, %tx;
crms_comb:
    setp.ge.u32 %p, %i, %len;
    @%p bra crms_comb_done;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %ca, %csrc, %addr;
    ld.global.f32 %v, [%ca];
    @%hasx add.u64 %ca, %cext, %addr;
    @%hasx ld.global.f32 %ce, [%ca];
    @%hasx add.rn.f32 %v, %v, %ce;
    mul.rn.f32 %v, %v, %cg;
    add.u64 %ca, %basein, %addr;
    ld.global.f32 %cr, [%ca];
    add.rn.f32 %cr, %cr, %v;
    st.global.f32 [%ca], %cr;
    add.u32 %i, %i, 256;
    bra crms_comb;
crms_comb_done:
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, %tx;
crms_sum:
    setp.ge.u32 %p, %i, %len;
    @%p bra crms_red;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %basein, %addr;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %sum, %v, %v, %sum;
    add.u32 %i, %i, 256;
    bra crms_sum;
crms_red:
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    st.shared.f32 [%off], %sum;
    bar.sync 0;
    mov.u32 %stride, 128;
crms_tree:
    setp.eq.u32 %p, %stride, 0;
    @%p bra crms_scale;
    setp.ge.u32 %p, %tx, %stride;
    @%p bra crms_skip;
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    ld.shared.f32 %sum, [%off];
    mul.lo.u32 %i, %stride, 4;
    add.u32 %i, %off, %i;
    ld.shared.f32 %v, [%i];
    add.f32 %sum, %sum, %v;
    st.shared.f32 [%off], %sum;
crms_skip:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra crms_tree;
crms_scale:
    ld.shared.f32 %sum, [%sm0];
    cvt.rn.f32.u32 %v, %len;
    div.rn.f32 %sum, %sum, %v;
    add.f32 %sum, %sum, %eps;
    sqrt.rn.f32 %inv, %sum;
    mov.f32 %one, 0f3f800000;
    div.rn.f32 %scale, %one, %inv;
    mov.u32 %i, %tx;
crms_write:
    setp.ge.u32 %p, %i, %len;
    @%p bra crms_done;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %basein, %addr;
    ld.global.f32 %v, [%addr];
    mul.f32 %v, %v, %scale;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %basew, %addr;
    ld.global.f32 %w, [%addr];
    mul.f32 %v, %v, %w;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %baseout, %addr;
    st.global.f32 [%addr], %v;
    add.u32 %i, %i, 256;
    bra crms_write;
crms_done:
    ret;
}
"""
