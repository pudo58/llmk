"""Hyper-connection cho cả lô: cùng phép tính và cách làm tròn với `gemv_hc.py`, thêm trục token."""

HCB_RMS = """
// Batched HC (prefill): one launch per stage for many tokens. ctaid.y = token.
// hcb_rms: like rms_rows, but the residual of token t is ptab[t] (u64 device pointer table)
// and the output is xn[t * width + row * len ..].
.visible .entry hcb_rms(
    .param .u64 hbr_tab,
    .param .u64 hbr_w,
    .param .u64 hbr_out,
    .param .u32 hbr_len,
    .param .f32 hbr_eps,
    .param .u32 hbr_width
)
{
    .reg .pred %p;
    .reg .f32 %sum, %v, %w, %eps, %inv, %scale, %one;
    .reg .u32 %tx, %len, %i, %stride, %row, %off, %sm0, %t, %width, %o2;
    .reg .u64 %in, %wt, %out, %addr, %basein, %basew, %baseout, %tab;
    .shared .align 4 .b8 hbr_sm[1024];

    mov.u32 %tx, %tid.x;
    mov.u32 %row, %ctaid.x;
    mov.u32 %t, %ctaid.y;
    mov.u32 %sm0, hbr_sm;
    ld.param.u32 %len, [hbr_len];
    ld.param.f32 %eps, [hbr_eps];
    ld.param.u64 %tab, [hbr_tab];
    ld.param.u64 %wt, [hbr_w];
    ld.param.u64 %out, [hbr_out];
    ld.param.u32 %width, [hbr_width];
    mul.wide.u32 %addr, %t, 8;
    add.u64 %addr, %tab, %addr;
    ld.global.u64 %in, [%addr];
    mul.lo.u32 %off, %row, %len;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %basein, %in, %addr;
    add.u64 %basew, %wt, %addr;
    mul.lo.u32 %o2, %t, %width;
    add.u32 %o2, %o2, %off;
    mul.wide.u32 %addr, %o2, 4;
    add.u64 %baseout, %out, %addr;
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, %tx;
hbr_sum:
    setp.ge.u32 %p, %i, %len;
    @%p bra hbr_red;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %basein, %addr;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %sum, %v, %v, %sum;
    add.u32 %i, %i, 256;
    bra hbr_sum;
hbr_red:
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    st.shared.f32 [%off], %sum;
    bar.sync 0;
    mov.u32 %stride, 128;
hbr_tree:
    setp.eq.u32 %p, %stride, 0;
    @%p bra hbr_scale;
    setp.ge.u32 %p, %tx, %stride;
    @%p bra hbr_skip;
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    ld.shared.f32 %sum, [%off];
    mul.lo.u32 %i, %stride, 4;
    add.u32 %i, %off, %i;
    ld.shared.f32 %v, [%i];
    add.f32 %sum, %sum, %v;
    st.shared.f32 [%off], %sum;
hbr_skip:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra hbr_tree;
hbr_scale:
    ld.shared.f32 %sum, [%sm0];
    cvt.rn.f32.u32 %v, %len;
    div.rn.f32 %sum, %sum, %v;
    add.f32 %sum, %sum, %eps;
    sqrt.rn.f32 %inv, %sum;
    mov.f32 %one, 0f3f800000;
    div.rn.f32 %scale, %one, %inv;
    mov.u32 %i, %tx;
hbr_write:
    setp.ge.u32 %p, %i, %len;
    @%p bra hbr_done;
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
    bra hbr_write;
hbr_done:
    ret;
}
"""

HCB_SS = """
// hcb_ss: y is [m, drows] from the down GEMM. v = y * scale; r < rank: silu(v) goes to
// pack[t * rank + r]; else v goes to inj[t * injs + r - rank]. 256 threads.
.visible .entry hcb_ss(
    .param .u64 hss_y,
    .param .u64 hss_pack,
    .param .u64 hss_inj,
    .param .u32 hss_drows,
    .param .u32 hss_rank,
    .param .u32 hss_injs,
    .param .u32 hss_total,
    .param .f32 hss_scale
)
{
    .reg .pred %p;
    .reg .f32 %v, %scale, %e, %one;
    .reg .u32 %idx, %drows, %rank, %injs, %total, %t, %r, %o;
    .reg .u64 %y, %pack, %inj, %addr;

    ld.param.u64 %y, [hss_y];
    ld.param.u64 %pack, [hss_pack];
    ld.param.u64 %inj, [hss_inj];
    ld.param.u32 %drows, [hss_drows];
    ld.param.u32 %rank, [hss_rank];
    ld.param.u32 %injs, [hss_injs];
    ld.param.u32 %total, [hss_total];
    ld.param.f32 %scale, [hss_scale];
    mov.u32 %idx, %ctaid.x;
    mul.lo.u32 %idx, %idx, 256;
    mov.u32 %o, %tid.x;
    add.u32 %idx, %idx, %o;
    setp.ge.u32 %p, %idx, %total;
    @%p bra hss_done;
    div.u32 %t, %idx, %drows;
    rem.u32 %r, %idx, %drows;
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %y, %addr;
    ld.global.f32 %v, [%addr];
    mul.f32 %v, %v, %scale;
    setp.ge.u32 %p, %r, %rank;
    @%p bra hss_toinj;
    mov.f32 %one, 0f3f800000;
    neg.f32 %e, %v;
    mul.f32 %e, %e, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %e, %e;
    add.f32 %e, %e, %one;
    div.rn.f32 %e, %one, %e;
    mul.f32 %v, %v, %e;
    mad.lo.u32 %o, %t, %rank, %r;
    mul.wide.u32 %addr, %o, 4;
    add.u64 %addr, %pack, %addr;
    st.global.f32 [%addr], %v;
    bra hss_done;
hss_toinj:
    sub.u32 %r, %r, %rank;
    mad.lo.u32 %o, %t, %injs, %r;
    mul.wide.u32 %addr, %o, 4;
    add.u64 %addr, %inj, %addr;
    st.global.f32 [%addr], %v;
hss_done:
    ret;
}
"""

HCB_MIX = """
// hcb_mix: mix_sig for token t = ctaid.y; xn/gate at t * width, out at t * ostride.
.visible .entry hcb_mix(
    .param .u64 hmx_xn,
    .param .u64 hmx_gate,
    .param .u64 hmx_out,
    .param .u32 hmx_hidden,
    .param .u32 hmx_hc,
    .param .f32 hmx_scale,
    .param .u32 hmx_width,
    .param .u32 hmx_ostride
)
{
    .reg .pred %p;
    .reg .f32 %acc, %v, %e, %one, %scale;
    .reg .u32 %idx, %hidden, %hc, %s, %off, %cta, %tx, %t, %width, %ostride;
    .reg .u64 %xn, %gate, %out, %addr;

    ld.param.u64 %xn, [hmx_xn];
    ld.param.u64 %gate, [hmx_gate];
    ld.param.u64 %out, [hmx_out];
    ld.param.u32 %hidden, [hmx_hidden];
    ld.param.u32 %hc, [hmx_hc];
    ld.param.f32 %scale, [hmx_scale];
    ld.param.u32 %width, [hmx_width];
    ld.param.u32 %ostride, [hmx_ostride];
    mov.u32 %t, %ctaid.y;
    mul.lo.u32 %off, %t, %width;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %xn, %xn, %addr;
    add.u64 %gate, %gate, %addr;
    mul.lo.u32 %off, %t, %ostride;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %out, %out, %addr;
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mul.lo.u32 %idx, %cta, 256;
    add.u32 %idx, %idx, %tx;
    setp.ge.u32 %p, %idx, %hidden;
    @%p bra hmx_done;
    mov.f32 %one, 0f3f800000;
    mov.f32 %acc, 0f00000000;
    mov.u32 %s, 0;
hmx_loop:
    setp.ge.u32 %p, %s, %hc;
    @%p bra hmx_store;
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
    bra hmx_loop;
hmx_store:
    mul.f32 %acc, %acc, %scale;
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %out, %addr;
    st.global.f32 [%addr], %acc;
hmx_done:
    ret;
}
"""

HCB_COMB = """
// Step A: hc_combine for a whole prefill batch in one launch. ctaid.y = token t:
// R_t[s*hidden+i] += (src[t*hidden+i] (+ extra[t*hidden+i] when flag[t] != 0)) * gain[t*hc+s].
// Same add/mul/add rounding as hc_combine, so it is bit-identical per token.
.visible .entry hcb_comb(
    .param .u64 ptab,
    .param .u64 psrc,
    .param .u64 pextra,
    .param .u64 pflag,
    .param .u64 pgain,
    .param .u32 phidden,
    .param .u32 ptotal
)
{
    .reg .pred %p, %q;
    .reg .f32 %v, %e, %g, %r;
    .reg .u32 %idx, %total, %hidden, %s, %i, %cta, %tx, %t, %hc, %fl;
    .reg .u64 %tab, %res, %src, %extra, %flag, %gain, %a, %off;

    ld.param.u64 %tab, [ptab];
    ld.param.u64 %src, [psrc];
    ld.param.u64 %extra, [pextra];
    ld.param.u64 %flag, [pflag];
    ld.param.u64 %gain, [pgain];
    ld.param.u32 %hidden, [phidden];
    ld.param.u32 %total, [ptotal];
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %cta, 128, %tx;
    setp.ge.u32 %p, %idx, %total;
    @%p bra hcbc_done;
    mov.u32 %t, %ctaid.y;
    mul.wide.u32 %a, %t, 8;
    add.u64 %a, %tab, %a;
    ld.global.u64 %res, [%a];
    mul.wide.u32 %off, %t, %hidden;
    shl.b64 %off, %off, 2;
    add.u64 %src, %src, %off;
    div.u32 %s, %idx, %hidden;
    rem.u32 %i, %idx, %hidden;
    mul.wide.u32 %a, %i, 4;
    add.u64 %a, %src, %a;
    ld.global.f32 %v, [%a];
    mul.wide.u32 %a, %t, 4;
    add.u64 %a, %flag, %a;
    ld.global.u32 %fl, [%a];
    setp.eq.u32 %q, %fl, 0;
    @%q bra hcbc_scale;
    add.u64 %extra, %extra, %off;
    mul.wide.u32 %a, %i, 4;
    add.u64 %a, %extra, %a;
    ld.global.f32 %e, [%a];
    add.rn.f32 %v, %v, %e;
hcbc_scale:
    div.u32 %hc, %total, %hidden;
    mad.lo.u32 %fl, %t, %hc, %s;
    mul.wide.u32 %a, %fl, 4;
    add.u64 %a, %gain, %a;
    ld.global.f32 %g, [%a];
    mul.rn.f32 %v, %v, %g;
    mul.wide.u32 %a, %idx, 4;
    add.u64 %a, %res, %a;
    ld.global.f32 %r, [%a];
    add.rn.f32 %r, %r, %v;
    st.global.f32 [%a], %r;
hcbc_done:
    ret;
}
"""
