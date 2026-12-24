"""Attention đầy đủ khi viết từng token (`attn_*`) và khi đọc theo lô (`*_rows`).

`prep` chuẩn hoá và xoay Q/K, `part` tính một đoạn vị trí của một head (`gemv_attn_part.py`), `merge` gộp
các đoạn. `attn_dec` làm cả ba khi không chia đoạn. Bản `rows` cùng phép tính, thêm trục token.
"""

PREP = """?!rows|
?!rows|
?!rows|// L11: attention decode on the GPU. attn_prep: one 256-thread block per head
?!rows|// (n_q q heads, then n_kv k heads). RMS norm over head (=256) then IMRoPE with a
?!rows|// host (sin, cos) table of 'half' pairs; k heads also copy v into the KV cache.
?!rows|.visible .entry attn_prep(
?rows|// Prefill, Qwen4 16:2 heads, d=256. Same reductions as attention decode.
?rows|// QKV stride 9216, Q (normalized) stride 4096, K and V stride 512.
?rows|.visible .entry prep_rows(
    .param .u64 pqg,
    .param .u64 pk,
    .param .u64 pv,
    .param .u64 pqw,
    .param .u64 pkw,
    .param .u64 ptab,
    .param .u32 phalf,
    .param .u64 pqo,
    .param .u64 pko,
    .param .u64 pvo,
    .param .f32 peps,
    .param .u32 pnq
)
{
    .reg .pred %p, %isq;
    .reg .f32 %x, %s, %t, %w, %n, %sc, %eps, %x1, %sn, %cs, %a, %b;
    .reg .u32 %tx, %blk, %nq, %half, %two, %kvh, %stride;
    .reg .u64 %src, %wt, %dst, %addr, %off, %va, %vb, %t4, %ra, %ra2, %ra3, %o2, %xa, %xa2, %xa3, %tb, %o8, %oh;
    .shared .align 4 .f32 ap_red[256];
    .shared .align 4 .f32 ap_x[256];

?rows|    .reg .u32 %token;
?rows|    .reg .u64 %inrow,%kvrow,%qrow;
?rows|    mov.u32 %token,%ctaid.y;
?rows|    mul.wide.u32 %inrow,%token,36864;
?rows|    mul.wide.u32 %kvrow,%token,2048;
?rows|    mul.wide.u32 %qrow,%token,16384;
    mov.u32 %tx, %tid.x;
    mov.u32 %blk, %ctaid.x;
    ld.param.u32 %nq, [pnq];
    mul.wide.u32 %t4, %tx, 4;
    setp.lt.u32 %isq, %blk, %nq;
    @%isq bra AP_Q;
    sub.u32 %kvh, %blk, %nq;
    mul.wide.u32 %off, %kvh, 1024;
    ld.param.u64 %src, [pk];
?rows|    add.u64 %src,%src,%inrow;
    add.u64 %src, %src, %off;
    ld.param.u64 %wt, [pkw];
    ld.param.u64 %dst, [pko];
?rows|    add.u64 %dst,%dst,%kvrow;
    add.u64 %dst, %dst, %off;
    ld.param.u64 %va, [pv];
?rows|    add.u64 %va,%va,%inrow;
    add.u64 %va, %va, %off;
    ld.param.u64 %vb, [pvo];
?rows|    add.u64 %vb,%vb,%kvrow;
    add.u64 %vb, %vb, %off;
    add.u64 %va, %va, %t4;
    add.u64 %vb, %vb, %t4;
    ld.global.f32 %x, [%va];
    st.global.f32 [%vb], %x;
    bra AP_GO;
AP_Q:
    mul.wide.u32 %off, %blk, 2048;
    ld.param.u64 %src, [pqg];
?rows|    add.u64 %src,%src,%inrow;
    add.u64 %src, %src, %off;
    ld.param.u64 %wt, [pqw];
    mul.wide.u32 %off, %blk, 1024;
    ld.param.u64 %dst, [pqo];
?rows|    add.u64 %dst,%dst,%qrow;
    add.u64 %dst, %dst, %off;
AP_GO:
    add.u64 %addr, %src, %t4;
    ld.global.f32 %x, [%addr];
    mul.rn.f32 %s, %x, %x;
    mov.u64 %ra, ap_red;
    add.u64 %ra2, %ra, %t4;
    st.shared.f32 [%ra2], %s;
    bar.sync 0;
    mov.u32 %stride, 128;
AP_RED:
    setp.ge.u32 %p, %tx, %stride;
    @%p bra AP_RS;
    mul.wide.u32 %o2, %stride, 4;
    add.u64 %ra3, %ra2, %o2;
    ld.shared.f32 %t, [%ra3];
    ld.shared.f32 %s, [%ra2];
    add.rn.f32 %s, %s, %t;
    st.shared.f32 [%ra2], %s;
AP_RS:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    setp.ne.u32 %p, %stride, 0;
    @%p bra AP_RED;
    ld.shared.f32 %s, [ap_red];
    div.rn.f32 %s, %s, 0f43800000;
    ld.param.f32 %eps, [peps];
    add.rn.f32 %s, %s, %eps;
    sqrt.rn.f32 %s, %s;
    rcp.rn.f32 %sc, %s;
    add.u64 %addr, %wt, %t4;
    ld.global.f32 %w, [%addr];
    mul.rn.f32 %n, %x, %sc;
    mul.rn.f32 %n, %n, %w;
    mov.u64 %xa, ap_x;
    add.u64 %xa2, %xa, %t4;
    st.shared.f32 [%xa2], %n;
    bar.sync 0;
    ld.param.u32 %half, [phalf];
    shl.b32 %two, %half, 1;
    setp.lt.u32 %p, %tx, %half;
    @%p bra AP_ROT;
    setp.lt.u32 %p, %tx, %two;
    @%p bra AP_END;
    add.u64 %addr, %dst, %t4;
    st.global.f32 [%addr], %n;
    bra AP_END;
AP_ROT:
    ld.param.u64 %tb, [ptab];
?rows|    mul.lo.u32 %token,%token,%half;
?rows|    mul.wide.u32 %o8,%token,8;
?rows|    add.u64 %tb,%tb,%o8;
    mul.wide.u32 %o8, %tx, 8;
    add.u64 %tb, %tb, %o8;
    ld.global.f32 %sn, [%tb];
    ld.global.f32 %cs, [%tb+4];
    mul.wide.u32 %oh, %half, 4;
    add.u64 %xa3, %xa2, %oh;
    ld.shared.f32 %x1, [%xa3];
    mul.rn.f32 %a, %n, %cs;
    mul.rn.f32 %b, %x1, %sn;
    sub.rn.f32 %a, %a, %b;
    add.u64 %addr, %dst, %t4;
    st.global.f32 [%addr], %a;
    mul.rn.f32 %a, %n, %sn;
    mul.rn.f32 %b, %x1, %cs;
    add.rn.f32 %a, %a, %b;
    add.u64 %addr, %addr, %oh;
    st.global.f32 [%addr], %a;
AP_END:
    ret;
}
"""

DEC = """
// L11: one 256-thread block per q head h (kv head h / group). Scores for all
// n_pos (<= 2048) cached positions: warp w takes positions w, w+8, ...; lanes
// split the 256-dim dot, shuffle-reduce. Softmax (ex2.approx), P.V with one
// output dim per thread, then * sigmoid(gate). K/V rows are kv_dim floats.
.visible .entry attn_dec(
    .param .u64 pq,
    .param .u64 pk,
    .param .u64 pv,
    .param .u64 pg,
    .param .u64 po,
    .param .u32 pnpos,
    .param .u32 pkvd,
    .param .u32 pgroup,
    .param .f32 pscale
)
{
    .reg .pred %p, %l0;
    .reg .f32 %acc, %t, %qv, %kv, %m, %e, %sum, %scale, %g, %one;
    .reg .u32 %tx, %h, %kvh, %group, %npos, %kvd, %warp, %lane, %pp, %j, %idx, %stride;
    .reg .u64 %q, %k, %v, %gp, %o, %addr, %t4, %rowb, %kb, %rowp, %sa, %qa, %ra, %ra2, %ra3, %o2, %vb;
    .shared .align 4 .f32 ad_q[256];
    .shared .align 4 .f32 ad_s[2048];
    .shared .align 4 .f32 ad_r[256];

    mov.u32 %tx, %tid.x;
    mov.u32 %h, %ctaid.x;
    ld.param.u32 %npos, [pnpos];
    ld.param.u32 %kvd, [pkvd];
    ld.param.u32 %group, [pgroup];
    ld.param.f32 %scale, [pscale];
    div.u32 %kvh, %h, %group;
    mul.wide.u32 %t4, %tx, 4;
    ld.param.u64 %q, [pq];
    mul.wide.u32 %addr, %h, 1024;
    add.u64 %q, %q, %addr;
    add.u64 %addr, %q, %t4;
    ld.global.f32 %qv, [%addr];
    mov.u64 %qa, ad_q;
    add.u64 %addr, %qa, %t4;
    st.shared.f32 [%addr], %qv;
    bar.sync 0;
    shr.u32 %warp, %tx, 5;
    and.b32 %lane, %tx, 31;
    setp.eq.u32 %l0, %lane, 0;
    mul.wide.u32 %rowb, %kvd, 4;
    ld.param.u64 %k, [pk];
    mul.wide.u32 %addr, %kvh, 1024;
    add.u64 %kb, %k, %addr;
    mov.u64 %sa, ad_s;
    mov.u32 %pp, %warp;
AD_QK:
    setp.ge.u32 %p, %pp, %npos;
    @%p bra AD_QKD;
    cvt.u64.u32 %addr, %pp;
    mul.lo.u64 %rowp, %addr, %rowb;
    add.u64 %rowp, %rowp, %kb;
    mov.f32 %acc, 0f00000000;
    mov.u32 %j, 0;
AD_DOT:
    shl.b32 %idx, %j, 5;
    add.u32 %idx, %idx, %lane;
    mul.wide.u32 %addr, %idx, 4;
    add.u64 %o2, %qa, %addr;
    ld.shared.f32 %qv, [%o2];
    add.u64 %o2, %rowp, %addr;
    ld.global.f32 %kv, [%o2];
    fma.rn.f32 %acc, %qv, %kv, %acc;
    add.u32 %j, %j, 1;
    setp.lt.u32 %p, %j, 8;
    @%p bra AD_DOT;
    shfl.sync.bfly.b32 %t, %acc, 16, 31, -1;
    add.f32 %acc, %acc, %t;
    shfl.sync.bfly.b32 %t, %acc, 8, 31, -1;
    add.f32 %acc, %acc, %t;
    shfl.sync.bfly.b32 %t, %acc, 4, 31, -1;
    add.f32 %acc, %acc, %t;
    shfl.sync.bfly.b32 %t, %acc, 2, 31, -1;
    add.f32 %acc, %acc, %t;
    shfl.sync.bfly.b32 %t, %acc, 1, 31, -1;
    add.f32 %acc, %acc, %t;
    @!%l0 bra AD_QKN;
    mul.f32 %acc, %acc, %scale;
    mul.wide.u32 %addr, %pp, 4;
    add.u64 %o2, %sa, %addr;
    st.shared.f32 [%o2], %acc;
AD_QKN:
    add.u32 %pp, %pp, 8;
    bra AD_QK;
AD_QKD:
    bar.sync 0;
    mov.f32 %m, 0fff800000;
    mov.u32 %pp, %tx;
AD_MX:
    setp.ge.u32 %p, %pp, %npos;
    @%p bra AD_MXD;
    mul.wide.u32 %addr, %pp, 4;
    add.u64 %o2, %sa, %addr;
    ld.shared.f32 %t, [%o2];
    max.f32 %m, %m, %t;
    add.u32 %pp, %pp, 256;
    bra AD_MX;
AD_MXD:
    mov.u64 %ra, ad_r;
    add.u64 %ra2, %ra, %t4;
    st.shared.f32 [%ra2], %m;
    bar.sync 0;
    mov.u32 %stride, 128;
AD_RM:
    setp.ge.u32 %p, %tx, %stride;
    @%p bra AD_RMS;
    mul.wide.u32 %o2, %stride, 4;
    add.u64 %ra3, %ra2, %o2;
    ld.shared.f32 %t, [%ra3];
    ld.shared.f32 %m, [%ra2];
    max.f32 %m, %m, %t;
    st.shared.f32 [%ra2], %m;
AD_RMS:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    setp.ne.u32 %p, %stride, 0;
    @%p bra AD_RM;
    ld.shared.f32 %m, [ad_r];
    bar.sync 0;
    mov.f32 %sum, 0f00000000;
    mov.u32 %pp, %tx;
AD_EX:
    setp.ge.u32 %p, %pp, %npos;
    @%p bra AD_EXD;
    mul.wide.u32 %addr, %pp, 4;
    add.u64 %o2, %sa, %addr;
    ld.shared.f32 %t, [%o2];
    sub.f32 %t, %t, %m;
    mul.f32 %t, %t, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %e, %t;
    st.shared.f32 [%o2], %e;
    add.f32 %sum, %sum, %e;
    add.u32 %pp, %pp, 256;
    bra AD_EX;
AD_EXD:
    st.shared.f32 [%ra2], %sum;
    bar.sync 0;
    mov.u32 %stride, 128;
AD_RS2:
    setp.ge.u32 %p, %tx, %stride;
    @%p bra AD_RSS;
    mul.wide.u32 %o2, %stride, 4;
    add.u64 %ra3, %ra2, %o2;
    ld.shared.f32 %t, [%ra3];
    ld.shared.f32 %sum, [%ra2];
    add.f32 %sum, %sum, %t;
    st.shared.f32 [%ra2], %sum;
AD_RSS:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    setp.ne.u32 %p, %stride, 0;
    @%p bra AD_RS2;
    ld.shared.f32 %sum, [ad_r];
    ld.param.u64 %v, [pv];
    mul.wide.u32 %addr, %kvh, 1024;
    add.u64 %vb, %v, %addr;
    add.u64 %vb, %vb, %t4;
    mov.f32 %acc, 0f00000000;
    mov.u32 %pp, 0;
AD_PV:
    setp.ge.u32 %p, %pp, %npos;
    @%p bra AD_PVD;
    mul.wide.u32 %addr, %pp, 4;
    add.u64 %o2, %sa, %addr;
    ld.shared.f32 %e, [%o2];
    ld.global.f32 %kv, [%vb];
    fma.rn.f32 %acc, %e, %kv, %acc;
    add.u64 %vb, %vb, %rowb;
    add.u32 %pp, %pp, 1;
    bra AD_PV;
AD_PVD:
    div.rn.f32 %acc, %acc, %sum;
    ld.param.u64 %gp, [pg];
    mul.wide.u32 %addr, %h, 2048;
    add.u64 %gp, %gp, %addr;
    add.u64 %gp, %gp, 1024;
    add.u64 %gp, %gp, %t4;
    ld.global.f32 %g, [%gp];
    neg.f32 %g, %g;
    mul.f32 %g, %g, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %g, %g;
    mov.f32 %one, 0f3f800000;
    add.f32 %g, %g, %one;
    div.rn.f32 %acc, %acc, %g;
    ld.param.u64 %o, [po];
    mul.wide.u32 %addr, %h, 1024;
    add.u64 %o, %o, %addr;
    add.u64 %o, %o, %t4;
    st.global.f32 [%o], %acc;
    ret;
}
"""

MERGE = """
?!rows|// L12: merge the S partials of attn_part for head h (block 256, one dim per
?!rows|// thread), divide by the merged sum and multiply by sigmoid(gate).
?!rows|.visible .entry attn_merge(
?rows|.visible .entry merge_rows(
    .param .u64 ppart,
    .param .u64 pg,
    .param .u64 po,
?!rows|    .param .u32 pns
?rows|    .param .u64 psel
)
{
    .reg .pred %p;
    .reg .f32 %mx, %ms, %ls, %w, %l, %acc, %a, %g, %one, %t;
    .reg .u32 %tx, %h, %ns, %s, %slot;
    .reg .u64 %pb, %base, %addr, %t4, %gp, %o;

    mov.u32 %tx, %tid.x;
    mov.u32 %h, %ctaid.x;
?!rows|    ld.param.u32 %ns, [pns];
?rows|    .reg .u32 %token;
?rows|    .reg .u64 %sel;
?rows|    mov.u32 %token,%ctaid.y;
?rows|    ld.param.u64 %sel,[psel];
?rows|    mul.wide.u32 %addr,%token,16;
?rows|    add.u64 %sel,%sel,%addr;
?rows|    ld.global.u32 %ns,[%sel+4];
    mul.wide.u32 %t4, %tx, 4;
    ld.param.u64 %pb, [ppart];
?rows|    mul.wide.u32 %addr,%token,133120;
?rows|    add.u64 %pb,%pb,%addr;
    mul.lo.u32 %slot, %h, %ns;
    mul.lo.u32 %slot, %slot, 260;
    mul.wide.u32 %addr, %slot, 4;
    add.u64 %base, %pb, %addr;
    mov.f32 %mx, 0fff800000;
    mov.u32 %s, 0;
    mov.u64 %addr, %base;
AM_MX:
    ld.global.f32 %ms, [%addr];
    max.f32 %mx, %mx, %ms;
    add.u64 %addr, %addr, 1040;
    add.u32 %s, %s, 1;
    setp.lt.u32 %p, %s, %ns;
    @%p bra AM_MX;
    mov.f32 %l, 0f00000000;
    mov.f32 %acc, 0f00000000;
    mov.u32 %s, 0;
    mov.u64 %addr, %base;
AM_SUM:
    ld.global.f32 %ms, [%addr];
    ld.global.f32 %ls, [%addr+4];
    sub.f32 %t, %ms, %mx;
    mul.f32 %t, %t, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %w, %t;
    fma.rn.f32 %l, %ls, %w, %l;
    add.u64 %o, %addr, 16;
    add.u64 %o, %o, %t4;
    ld.global.f32 %a, [%o];
    fma.rn.f32 %acc, %a, %w, %acc;
    add.u64 %addr, %addr, 1040;
    add.u32 %s, %s, 1;
    setp.lt.u32 %p, %s, %ns;
    @%p bra AM_SUM;
    div.rn.f32 %acc, %acc, %l;
    ld.param.u64 %gp, [pg];
?rows|    mul.wide.u32 %addr,%token,36864;
?rows|    add.u64 %gp,%gp,%addr;
    mul.wide.u32 %addr, %h, 2048;
    add.u64 %gp, %gp, %addr;
    add.u64 %gp, %gp, 1024;
    add.u64 %gp, %gp, %t4;
    ld.global.f32 %g, [%gp];
    neg.f32 %g, %g;
    mul.f32 %g, %g, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %g, %g;
    mov.f32 %one, 0f3f800000;
    add.f32 %g, %g, %one;
    div.rn.f32 %acc, %acc, %g;
    ld.param.u64 %o, [po];
?rows|    mul.wide.u32 %addr,%token,16384;
?rows|    add.u64 %o,%o,%addr;
    mul.wide.u32 %addr, %h, 1024;
    add.u64 %o, %o, %addr;
    add.u64 %o, %o, %t4;
    st.global.f32 [%o], %acc;
    ret;
}
"""

GATHER = """
// Step 3B: gather the K/V rows picked by the indexer into compact buffers.
// One 256-thread block per picked position i: dk[i*kvd+c] = k[sel[i]*kvd+c] (same for v).
.visible .entry attn_gather(
    .param .u64 ag_k,
    .param .u64 ag_v,
    .param .u64 ag_sel,
    .param .u64 ag_dk,
    .param .u64 ag_dv,
    .param .u32 ag_kvd
)
{
    .reg .pred %p;
    .reg .f32 %f;
    .reg .u32 %c, %i, %row, %kvd;
    .reg .u64 %k, %v, %sel, %dk, %dv, %a, %src, %dst, %t, %so, %do;

    ld.param.u64 %k, [ag_k];
    ld.param.u64 %v, [ag_v];
    ld.param.u64 %sel, [ag_sel];
    ld.param.u64 %dk, [ag_dk];
    ld.param.u64 %dv, [ag_dv];
    ld.param.u32 %kvd, [ag_kvd];
    mov.u32 %i, %ctaid.x;
    mov.u32 %c, %tid.x;
    mul.wide.u32 %a, %i, 4;
    add.u64 %a, %sel, %a;
    ld.global.u32 %row, [%a];
    mul.wide.u32 %so, %row, %kvd;
    mul.wide.u32 %do, %i, %kvd;
AG_LOOP:
    setp.ge.u32 %p, %c, %kvd;
    @%p bra AG_END;
    cvt.u64.u32 %t, %c;
    add.u64 %src, %so, %t;
    shl.b64 %src, %src, 2;
    add.u64 %dst, %do, %t;
    shl.b64 %dst, %dst, 2;
    add.u64 %a, %k, %src;
    ld.global.f32 %f, [%a];
    add.u64 %a, %dk, %dst;
    st.global.f32 [%a], %f;
    add.u64 %a, %v, %src;
    ld.global.f32 %f, [%a];
    add.u64 %a, %dv, %dst;
    st.global.f32 [%a], %f;
    add.u32 %c, %c, 256;
    bra AG_LOOP;
AG_END:
    ret;
}
"""
