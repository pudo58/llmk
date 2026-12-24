"""DeltaNet cho một token: tích chập theo kênh, chuẩn hoá head, cập nhật trạng thái."""

GDN = """
// One block per head, 128 threads. State stays on device. Layout s[j*d+i] = S[i][j].
.visible .entry gdn(
    .param .u64 ps,
    .param .u64 pq,
    .param .u64 pk,
    .param .u64 pv,
    .param .u64 pz,
    .param .u64 pg,
    .param .u64 pb,
    .param .u64 pnrm,
    .param .u64 po,
    .param .u32 pd,
    .param .u32 pnqk,
    .param .f32 peps
)
{
    .reg .pred %p, %pt;
    .reg .f32 %decay, %gv, %beta, %kv, %qv, %vv, %cell, %part, %sum, %dj, %ov, %zv, %nw, %eps, %scale, %one, %inv;
    .reg .u32 %tx, %d, %nqk, %head, %qk, %j, %i, %off, %sm0;
    .reg .u64 %s, %addr, %qbase, %kbase, %vbase, %zbase, %obase, %nbase;
    .shared .align 4 .b8 sm[512];

    ld.param.u32 %d, [pd];
    ld.param.u32 %nqk, [pnqk];
    ld.param.f32 %eps, [peps];
    mov.u32 %tx, %tid.x;
    mov.u32 %head, %ctaid.x;
    mov.u32 %sm0, sm;
    mov.f32 %one, 0f3f800000;
    rem.u32 %qk, %head, %nqk;
    mul.lo.u32 %off, %qk, %d;
    mul.wide.u32 %addr, %off, 4;
    ld.param.u64 %qbase, [pq];
    add.u64 %qbase, %qbase, %addr;
    ld.param.u64 %kbase, [pk];
    add.u64 %kbase, %kbase, %addr;
    mul.lo.u32 %off, %head, %d;
    mul.wide.u32 %addr, %off, 4;
    ld.param.u64 %vbase, [pv];
    add.u64 %vbase, %vbase, %addr;
    ld.param.u64 %zbase, [pz];
    add.u64 %zbase, %zbase, %addr;
    ld.param.u64 %obase, [po];
    add.u64 %obase, %obase, %addr;
    ld.param.u64 %nbase, [pnrm];
    ld.param.u64 %s, [ps];
    mul.lo.u32 %off, %d, %d;
    mul.lo.u32 %off, %off, %head;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %s, %s, %addr;
    mul.wide.u32 %addr, %tx, 4;
    add.u64 %addr, %kbase, %addr;
    ld.global.f32 %kv, [%addr];
    mul.wide.u32 %addr, %tx, 4;
    add.u64 %addr, %qbase, %addr;
    ld.global.f32 %qv, [%addr];
    mul.wide.u32 %addr, %head, 4;
    ld.param.u64 %nbase, [pg];
    add.u64 %addr, %nbase, %addr;
    ld.global.f32 %gv, [%addr];
    mul.wide.u32 %addr, %head, 4;
    ld.param.u64 %nbase, [pb];
    add.u64 %addr, %nbase, %addr;
    ld.global.f32 %beta, [%addr];
    ld.param.u64 %nbase, [pnrm];
    mul.f32 %decay, %gv, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %decay, %decay;
    cvt.rn.f32.u32 %inv, %d;
    sqrt.rn.f32 %inv, %inv;
    div.rn.f32 %scale, %one, %inv;
    mov.u32 %j, 0;
gdn_decay:
    setp.ge.u32 %p, %j, %d;
    @%p bra gdn_decay_done;
    mul.lo.u32 %off, %j, %d;
    add.u32 %off, %off, %tx;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %addr, %s, %addr;
    ld.global.f32 %cell, [%addr];
    mul.f32 %cell, %cell, %decay;
    st.global.f32 [%addr], %cell;
    add.u32 %j, %j, 1;
    bra gdn_decay;
gdn_decay_done:
    bar.sync 0;
    mov.u32 %j, 0;
gdn_delta:
    setp.ge.u32 %p, %j, %d;
    @%p bra gdn_delta_done;
    mul.lo.u32 %off, %j, %d;
    add.u32 %off, %off, %tx;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %addr, %s, %addr;
    ld.global.f32 %cell, [%addr];
    mul.f32 %part, %cell, %kv;
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    st.shared.f32 [%off], %part;
    bar.sync 0;
    setp.ne.u32 %pt, %tx, 0;
    @%pt bra gdn_delta_have;
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, 0;
gdn_dsum:
    setp.ge.u32 %p, %i, %d;
    @%p bra gdn_dsum_done;
    mul.lo.u32 %off, %i, 4;
    add.u32 %off, %sm0, %off;
    ld.shared.f32 %part, [%off];
    add.f32 %sum, %sum, %part;
    add.u32 %i, %i, 1;
    bra gdn_dsum;
gdn_dsum_done:
    mul.wide.u32 %addr, %j, 4;
    add.u64 %addr, %vbase, %addr;
    ld.global.f32 %vv, [%addr];
    sub.f32 %dj, %vv, %sum;
    mul.f32 %dj, %dj, %beta;
    st.shared.f32 [%sm0], %dj;
gdn_delta_have:
    bar.sync 0;
    ld.shared.f32 %dj, [%sm0];
    mul.f32 %part, %kv, %dj;
    add.f32 %cell, %cell, %part;
    mul.lo.u32 %off, %j, %d;
    add.u32 %off, %off, %tx;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %addr, %s, %addr;
    st.global.f32 [%addr], %cell;
    add.u32 %j, %j, 1;
    bra gdn_delta;
gdn_delta_done:
    bar.sync 0;
    mov.u32 %j, 0;
gdn_out:
    setp.ge.u32 %p, %j, %d;
    @%p bra gdn_out_done;
    mul.lo.u32 %off, %j, %d;
    add.u32 %off, %off, %tx;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %addr, %s, %addr;
    ld.global.f32 %cell, [%addr];
    mul.f32 %part, %cell, %qv;
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    st.shared.f32 [%off], %part;
    bar.sync 0;
    setp.ne.u32 %pt, %tx, 0;
    @%pt bra gdn_out_have;
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, 0;
gdn_osum:
    setp.ge.u32 %p, %i, %d;
    @%p bra gdn_osum_done;
    mul.lo.u32 %off, %i, 4;
    add.u32 %off, %sm0, %off;
    ld.shared.f32 %part, [%off];
    add.f32 %sum, %sum, %part;
    add.u32 %i, %i, 1;
    bra gdn_osum;
gdn_osum_done:
    mul.f32 %sum, %sum, %scale;
    mul.wide.u32 %addr, %j, 4;
    add.u64 %addr, %obase, %addr;
    st.global.f32 [%addr], %sum;
gdn_out_have:
    bar.sync 0;
    add.u32 %j, %j, 1;
    bra gdn_out;
gdn_out_done:
    bar.sync 0;
    mul.wide.u32 %addr, %tx, 4;
    add.u64 %addr, %obase, %addr;
    ld.global.f32 %ov, [%addr];
    mul.f32 %part, %ov, %ov;
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    st.shared.f32 [%off], %part;
    bar.sync 0;
    setp.ne.u32 %pt, %tx, 0;
    @%pt bra gdn_rms_have;
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, 0;
gdn_rsum:
    setp.ge.u32 %p, %i, %d;
    @%p bra gdn_rsum_done;
    mul.lo.u32 %off, %i, 4;
    add.u32 %off, %sm0, %off;
    ld.shared.f32 %part, [%off];
    add.f32 %sum, %sum, %part;
    add.u32 %i, %i, 1;
    bra gdn_rsum;
gdn_rsum_done:
    st.shared.f32 [%sm0], %sum;
gdn_rms_have:
    bar.sync 0;
    ld.shared.f32 %sum, [%sm0];
    cvt.rn.f32.u32 %inv, %d;
    div.rn.f32 %sum, %sum, %inv;
    add.f32 %sum, %sum, %eps;
    sqrt.rn.f32 %inv, %sum;
    div.rn.f32 %inv, %one, %inv;
    mul.wide.u32 %addr, %tx, 4;
    add.u64 %addr, %nbase, %addr;
    ld.global.f32 %nw, [%addr];
    mul.wide.u32 %addr, %tx, 4;
    add.u64 %addr, %zbase, %addr;
    ld.global.f32 %zv, [%addr];
    neg.f32 %part, %zv;
    mul.f32 %part, %part, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %part, %part;
    add.f32 %part, %part, %one;
    div.rn.f32 %part, %one, %part;
    mul.f32 %ov, %ov, %inv;
    mul.f32 %ov, %ov, %nw;
    mul.f32 %ov, %ov, %part;
    mul.wide.u32 %addr, %tx, 4;
    add.u64 %addr, %obase, %addr;
    st.global.f32 [%addr], %ov;
    ret;
}
"""

DWCONV = """
// Depthwise conv, dilation 1. One thread per channel. Then shift history.
.visible .entry dwconv(
    .param .u64 pcur,
    .param .u64 phist,
    .param .u64 pw,
    .param .u64 pout,
    .param .u32 pchannels,
    .param .u32 pk
)
{
    .reg .pred %p;
    .reg .f32 %sum, %sample, %wv, %curv;
    .reg .u32 %idx, %ch, %k, %kk, %hist, %lag, %t, %t2, %widx, %tx, %cta;
    .reg .u64 %cur, %histp, %wp, %out, %addr;

    ld.param.u64 %cur, [pcur];
    ld.param.u64 %histp, [phist];
    ld.param.u64 %wp, [pw];
    ld.param.u64 %out, [pout];
    ld.param.u32 %ch, [pchannels];
    ld.param.u32 %k, [pk];
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %cta, 128, %tx;
    setp.ge.u32 %p, %idx, %ch;
    @%p bra dw_done;
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %cur, %addr;
    ld.global.f32 %curv, [%addr];
    sub.u32 %hist, %k, 1;
    mov.f32 %sum, 0f00000000;
    mov.u32 %kk, 0;
dw_k:
    setp.ge.u32 %p, %kk, %k;
    @%p bra dw_store;
    sub.u32 %lag, %hist, %kk;
    setp.eq.u32 %p, %lag, 0;
    @%p bra dw_from_cur;
    sub.u32 %t, %hist, %lag;
    mul.lo.u32 %t, %t, %ch;
    add.u32 %t, %t, %idx;
    mul.wide.u32 %addr, %t, 4;
    add.u64 %addr, %histp, %addr;
    ld.global.f32 %sample, [%addr];
    bra dw_w;
dw_from_cur:
    mov.f32 %sample, %curv;
dw_w:
    mul.lo.u32 %widx, %idx, %k;
    add.u32 %widx, %widx, %kk;
    mul.wide.u32 %addr, %widx, 4;
    add.u64 %addr, %wp, %addr;
    ld.global.f32 %wv, [%addr];
    fma.rn.f32 %sum, %wv, %sample, %sum;
    add.u32 %kk, %kk, 1;
    bra dw_k;
dw_store:
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %addr, %out, %addr;
    st.global.f32 [%addr], %sum;
    setp.eq.u32 %p, %hist, 0;
    @%p bra dw_done;
    mov.u32 %t, 0;
dw_shift:
    sub.u32 %t2, %hist, 1;
    setp.ge.u32 %p, %t, %t2;
    @%p bra dw_tail;
    add.u32 %t2, %t, 1;
    mul.lo.u32 %t2, %t2, %ch;
    add.u32 %t2, %t2, %idx;
    mul.wide.u32 %addr, %t2, 4;
    add.u64 %addr, %histp, %addr;
    ld.global.f32 %sample, [%addr];
    mul.lo.u32 %t2, %t, %ch;
    add.u32 %t2, %t2, %idx;
    mul.wide.u32 %addr, %t2, 4;
    add.u64 %addr, %histp, %addr;
    st.global.f32 [%addr], %sample;
    add.u32 %t, %t, 1;
    bra dw_shift;
dw_tail:
    sub.u32 %t, %hist, 1;
    mul.lo.u32 %t, %t, %ch;
    add.u32 %t, %t, %idx;
    mul.wide.u32 %addr, %t, 4;
    add.u64 %addr, %histp, %addr;
    st.global.f32 [%addr], %curv;
dw_done:
    ret;
}
"""

L2_HEADS = """
// One block per head, 128 threads, d = 128. y = x / sqrt(sum(x^2)+eps).
.visible .entry l2_heads(
    .param .u64 px,
    .param .u32 pheads,
    .param .f32 peps
)
{
    .reg .pred %p;
    .reg .f32 %v, %sum, %eps, %inv, %one;
    .reg .u32 %tx, %i, %off, %sm0, %cta;
    .reg .u64 %x, %addr, %base;
    .shared .align 4 .b8 sm[512];

    ld.param.u64 %x, [px];
    ld.param.f32 %eps, [peps];
    mov.u32 %tx, %tid.x;
    mov.u32 %cta, %ctaid.x;
    setp.ge.u32 %p, %tx, 128;
    @%p bra l2_done;
    mov.u32 %sm0, sm;
    mul.lo.u32 %off, %cta, 128;
    add.u32 %off, %off, %tx;
    mul.wide.u32 %addr, %off, 4;
    add.u64 %base, %x, %addr;
    ld.global.f32 %v, [%base];
    mul.f32 %sum, %v, %v;
    mul.lo.u32 %off, %tx, 4;
    add.u32 %off, %sm0, %off;
    st.shared.f32 [%off], %sum;
    bar.sync 0;
    setp.ne.u32 %p, %tx, 0;
    @%p bra l2_scale;
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, 0;
l2_acc:
    setp.ge.u32 %p, %i, 128;
    @%p bra l2_inv;
    mul.lo.u32 %off, %i, 4;
    add.u32 %off, %sm0, %off;
    ld.shared.f32 %v, [%off];
    add.f32 %sum, %sum, %v;
    add.u32 %i, %i, 1;
    bra l2_acc;
l2_inv:
    add.f32 %sum, %sum, %eps;
    sqrt.rn.f32 %inv, %sum;
    mov.f32 %one, 0f3f800000;
    div.rn.f32 %inv, %one, %inv;
    st.shared.f32 [%sm0], %inv;
l2_scale:
    bar.sync 0;
    ld.shared.f32 %inv, [%sm0];
    ld.global.f32 %v, [%base];
    mul.f32 %v, %v, %inv;
    st.global.f32 [%base], %v;
l2_done:
    ret;
}
"""
