"""Một đoạn vị trí của một head attention: `attn_part` (một token) và `part_rows` (cả lô).

`part_rows` đọc số vị trí, số đoạn và danh sách vị trí được chọn từ bảng `psel`; danh sách rỗng là đọc hết.
"""

PART = """
?!rows|
?!rows|// L12: split-K (flash-decoding) partial of attn_dec. Grid (n_q, S); block
?!rows|// (h, s) covers positions [s*chunk, min(n_pos, (s+1)*chunk)). Writes
?!rows|// (max, sum, acc[256]) unnormalised to part[(h*S + s)*260 ..] (m, l, pad, pad, acc).
?!rows|.visible .entry attn_part(
?rows|// Each row has [count, splits, chunk, offset in u32]. offset=0 uses its
?rows|// causal prefix. Otherwise both QK and PV read the same selected rows directly.
?rows|.visible .entry part_rows(
    .param .u64 pq,
    .param .u64 pk,
    .param .u64 pv,
    .param .u64 ppart,
?!rows|    .param .u32 pnpos,
?!rows|    .param .u32 pkvd,
?!rows|    .param .u32 pgroup,
?!rows|    .param .f32 pscale,
?!rows|    .param .u32 pchunk
?rows|    .param .u64 psel
)
{
    .reg .pred %p, %l0, %t0;
    .reg .f32 %acc, %t, %qv, %kv, %m, %e, %sum, %scale;
    .reg .u32 %tx, %h, %kvh, %group, %npos, %kvd, %warp, %lane, %pp, %j, %idx, %stride, %s, %ns, %chunk, %lo, %hi, %cnt, %row, %slot;
    .reg .u64 %q, %k, %v, %addr, %t4, %rowb, %kb, %rowp, %sa, %qa, %ra, %ra2, %ra3, %o2, %vb, %pb;
    .shared .align 4 .f32 aq_q[256];
    .shared .align 4 .f32 aq_s[2048];
    .shared .align 4 .f32 aq_r[256];

?!rows|    mov.u32 %tx, %tid.x;
?!rows|    mov.u32 %h, %ctaid.x;
?!rows|    mov.u32 %s, %ctaid.y;
?!rows|    mov.u32 %ns, %nctaid.y;
?!rows|    ld.param.u32 %npos, [pnpos];
?!rows|    ld.param.u32 %kvd, [pkvd];
?!rows|    ld.param.u32 %group, [pgroup];
?!rows|    ld.param.f32 %scale, [pscale];
?!rows|    ld.param.u32 %chunk, [pchunk];
?rows|    .reg .u64 %indices,%idxaddr;
?rows|    .reg .u32 %token,%off;
?rows|    .reg .pred %sparse;
?rows|    mov.u32 %tx,%tid.x;
?rows|    mov.u32 %h,%ctaid.x;
?rows|    mov.u32 %token,%ctaid.y;
?rows|    shr.u32 %s,%h,4;
?rows|    and.b32 %h,%h,15;
?rows|    ld.param.u64 %indices,[psel];
?rows|    mul.wide.u32 %addr,%token,16;
?rows|    add.u64 %indices,%indices,%addr;
?rows|    ld.global.v4.u32 {%npos,%ns,%chunk,%off},[%indices];
?rows|    setp.ge.u32 %p,%s,%ns;
?rows|    @%p ret;
?rows|    setp.ne.u32 %sparse,%off,0;
?rows|    mul.wide.u32 %addr,%off,4;
?rows|    ld.param.u64 %indices,[psel];
?rows|    add.u64 %indices,%indices,%addr;
?rows|    mov.u32 %kvd,512;
?rows|    mov.u32 %group,8;
?rows|    mov.f32 %scale,0f3d800000;
    mul.lo.u32 %lo, %s, %chunk;
    add.u32 %hi, %lo, %chunk;
    min.u32 %hi, %hi, %npos;
    mov.u32 %cnt, 0;
    setp.gt.u32 %p, %hi, %lo;
    @%p sub.u32 %cnt, %hi, %lo;
    div.u32 %kvh, %h, %group;
    mul.wide.u32 %t4, %tx, 4;
    ld.param.u64 %q, [pq];
?rows|    mul.wide.u32 %addr,%token,16384;
?rows|    add.u64 %q,%q,%addr;
    mul.wide.u32 %addr, %h, 1024;
    add.u64 %q, %q, %addr;
    add.u64 %addr, %q, %t4;
    ld.global.f32 %qv, [%addr];
    mov.u64 %qa, aq_q;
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
    mov.u64 %sa, aq_s;
    mov.u32 %pp, %warp;
AQ_QK:
    setp.ge.u32 %p, %pp, %cnt;
    @%p bra AQ_QKD;
    add.u32 %row, %pp, %lo;
?rows|    @%sparse mul.wide.u32 %idxaddr,%row,4;
?rows|    @%sparse add.u64 %idxaddr,%indices,%idxaddr;
?rows|    @%sparse ld.global.u32 %row,[%idxaddr];
    cvt.u64.u32 %addr, %row;
    mul.lo.u64 %rowp, %addr, %rowb;
    add.u64 %rowp, %rowp, %kb;
    mov.f32 %acc, 0f00000000;
    mov.u32 %j, 0;
AQ_DOT:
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
    @%p bra AQ_DOT;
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
    @!%l0 bra AQ_QKN;
    mul.f32 %acc, %acc, %scale;
    mul.wide.u32 %addr, %pp, 4;
    add.u64 %o2, %sa, %addr;
    st.shared.f32 [%o2], %acc;
AQ_QKN:
    add.u32 %pp, %pp, 8;
    bra AQ_QK;
AQ_QKD:
    bar.sync 0;
    mov.f32 %m, 0fff800000;
    mov.u32 %pp, %tx;
AQ_MX:
    setp.ge.u32 %p, %pp, %cnt;
    @%p bra AQ_MXD;
    mul.wide.u32 %addr, %pp, 4;
    add.u64 %o2, %sa, %addr;
    ld.shared.f32 %t, [%o2];
    max.f32 %m, %m, %t;
    add.u32 %pp, %pp, 256;
    bra AQ_MX;
AQ_MXD:
    mov.u64 %ra, aq_r;
    add.u64 %ra2, %ra, %t4;
    st.shared.f32 [%ra2], %m;
    bar.sync 0;
    mov.u32 %stride, 128;
AQ_RM:
    setp.ge.u32 %p, %tx, %stride;
    @%p bra AQ_RMS;
    mul.wide.u32 %o2, %stride, 4;
    add.u64 %ra3, %ra2, %o2;
    ld.shared.f32 %t, [%ra3];
    ld.shared.f32 %m, [%ra2];
    max.f32 %m, %m, %t;
    st.shared.f32 [%ra2], %m;
AQ_RMS:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    setp.ne.u32 %p, %stride, 0;
    @%p bra AQ_RM;
    ld.shared.f32 %m, [aq_r];
    bar.sync 0;
    mov.f32 %sum, 0f00000000;
    mov.u32 %pp, %tx;
AQ_EX:
    setp.ge.u32 %p, %pp, %cnt;
    @%p bra AQ_EXD;
    mul.wide.u32 %addr, %pp, 4;
    add.u64 %o2, %sa, %addr;
    ld.shared.f32 %t, [%o2];
    sub.f32 %t, %t, %m;
    mul.f32 %t, %t, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %e, %t;
    st.shared.f32 [%o2], %e;
    add.f32 %sum, %sum, %e;
    add.u32 %pp, %pp, 256;
    bra AQ_EX;
AQ_EXD:
    st.shared.f32 [%ra2], %sum;
    bar.sync 0;
    mov.u32 %stride, 128;
AQ_RS2:
    setp.ge.u32 %p, %tx, %stride;
    @%p bra AQ_RSS;
    mul.wide.u32 %o2, %stride, 4;
    add.u64 %ra3, %ra2, %o2;
    ld.shared.f32 %t, [%ra3];
    ld.shared.f32 %sum, [%ra2];
    add.f32 %sum, %sum, %t;
    st.shared.f32 [%ra2], %sum;
AQ_RSS:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    setp.ne.u32 %p, %stride, 0;
    @%p bra AQ_RS2;
    ld.shared.f32 %sum, [aq_r];
    ld.param.u64 %v, [pv];
    mul.wide.u32 %addr, %kvh, 1024;
    add.u64 %vb, %v, %addr;
    add.u64 %vb, %vb, %t4;
?!rows|    cvt.u64.u32 %addr, %lo;
?!rows|    mul.lo.u64 %addr, %addr, %rowb;
?!rows|    add.u64 %vb, %vb, %addr;
    mov.f32 %acc, 0f00000000;
    mov.u32 %pp, 0;
AQ_PV:
    setp.ge.u32 %p, %pp, %cnt;
    @%p bra AQ_PVD;
    mul.wide.u32 %addr, %pp, 4;
    add.u64 %o2, %sa, %addr;
    ld.shared.f32 %e, [%o2];
?!rows|    ld.global.f32 %kv, [%vb];
?rows|    add.u32 %row,%pp,%lo;
?rows|    @%sparse mul.wide.u32 %idxaddr,%row,4;
?rows|    @%sparse add.u64 %idxaddr,%indices,%idxaddr;
?rows|    @%sparse ld.global.u32 %row,[%idxaddr];
?rows|    mul.wide.u32 %addr,%row,2048;
?rows|    add.u64 %addr,%vb,%addr;
?rows|    ld.global.f32 %kv,[%addr];
    fma.rn.f32 %acc, %e, %kv, %acc;
?!rows|    add.u64 %vb, %vb, %rowb;
    add.u32 %pp, %pp, 1;
    bra AQ_PV;
AQ_PVD:
    mad.lo.u32 %slot, %h, %ns, %s;
    mul.lo.u32 %slot, %slot, 260;
    ld.param.u64 %pb, [ppart];
?rows|    mul.wide.u32 %addr,%token,133120;
?rows|    add.u64 %pb,%pb,%addr;
    mul.wide.u32 %addr, %slot, 4;
    add.u64 %pb, %pb, %addr;
    setp.eq.u32 %t0, %tx, 0;
    @%t0 st.global.f32 [%pb], %m;
    @%t0 st.global.f32 [%pb+4], %sum;
    add.u64 %pb, %pb, 16;
    add.u64 %pb, %pb, %t4;
    st.global.f32 [%pb], %acc;
    ret;
}
"""
