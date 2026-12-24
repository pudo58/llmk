"""Sinh delta.ptx: DeltaNet khi đọc theo lô, và bản gộp cho một token.

- `conv_rows`, `conv_commit`: tích chập theo kênh của cả lô rồi lưu ba hàng cuối;
- `recur_rows`: cập nhật trạng thái qua mọi token của lô, cùng phép tính và thứ tự cộng với `gdn2`;
- `rms_gate`: chuẩn hoá và cổng ở cuối `gdn2`. `gen_plain.py` dùng lại cho cổng silu;
- `delta_fused`: tích chập, silu và chuẩn hoá head của một token trong một lần launch.

Chạy: python crates/llmk-decoder/src/gpu/gen_delta.py
"""

import sys

# Không để lại __pycache__ trong cây mã nguồn.
sys.dont_write_bytecode = True

from ptx_text import fill, write  # noqa: E402

CONV_ROWS = """// DeltaNet prefill only. Input [T,12288], history [3,8192] oldest first.
// Split QK and V so the original l2_heads sees a contiguous [T*32,128].
.visible .entry conv_rows(
    .param .u64 px,.param .u64 ph,.param .u64 pw,.param .u64 py,.param .u32 pm)
{
    .reg .pred %p;
    .reg .u32 %ch,%t,%m,%i,%j,%l;
    .reg .u64 %x,%h,%w,%y,%a,%b;
    .reg .f32 %v,%f,%s,%e;
    ld.param.u64 %x,[px];
    ld.param.u64 %h,[ph];
    ld.param.u64 %w,[pw];
    ld.param.u64 %y,[py];
    ld.param.u32 %m,[pm];
    mov.u32 %ch,%ctaid.x;
    mov.u32 %i,%tid.x;
    mad.lo.u32 %ch,%ch,128,%i;
    mov.u32 %t,%ctaid.y;
    mul.wide.u32 %a,%ch,16;
    add.u64 %w,%w,%a;
    mov.f32 %s,0f00000000;
    mov.u32 %l,0;
cr_loop:
    add.u32 %i,%t,%l;
    setp.lt.u32 %p,%i,3;
    sub.u32 %j,%i,3;
    mad.lo.u32 %i,%i,8192,%ch;
    mad.lo.u32 %j,%j,12288,%ch;
    selp.u32 %i,%i,%j,%p;
    selp.u64 %b,%h,%x,%p;
    mul.wide.u32 %a,%i,4;
    add.u64 %a,%b,%a;
    ld.global.f32 %v,[%a];
    ld.global.f32 %f,[%w];
    fma.rn.f32 %s,%f,%v,%s;
    add.u64 %w,%w,4;
    add.u32 %l,%l,1;
    setp.lt.u32 %p,%l,4;
    @%p bra cr_loop;
    neg.f32 %e,%s;
    mul.f32 %e,%e,0f3fb8aa3b;
    ex2.approx.ftz.f32 %e,%e;
    add.f32 %e,%e,0f3f800000;
    div.rn.f32 %s,%s,%e;
    setp.ge.u32 %p,%ch,4096;
    @%p add.u32 %t,%t,%m;
    and.b32 %ch,%ch,4095;
    mad.lo.u32 %i,%t,4096,%ch;
    mul.wide.u32 %a,%i,4;
    add.u64 %a,%y,%a;
    st.global.f32 [%a],%s;
    ret;
}
"""

CONV_COMMIT = """
// Each thread owns a full history column. When M<3, shift older rows first.
.visible .entry conv_commit(.param .u64 px,.param .u64 ph,.param .u32 pm)
{
    .reg .u32 %ch,%i,%j,%l,%m;
    .reg .u64 %x,%h,%a,%b,%dst;
    .reg .pred %p;
    .reg .f32 %v;
    ld.param.u64 %x,[px];
    ld.param.u64 %h,[ph];
    ld.param.u32 %m,[pm];
    mov.u32 %ch,%ctaid.x;
    mov.u32 %i,%tid.x;
    mad.lo.u32 %ch,%ch,128,%i;
    mul.wide.u32 %a,%ch,4;
    add.u64 %dst,%h,%a;
    mov.u32 %l,0;
cc_loop:
    add.u32 %i,%m,%l;
    setp.lt.u32 %p,%i,3;
    sub.u32 %j,%i,3;
    mad.lo.u32 %i,%i,8192,%ch;
    mad.lo.u32 %j,%j,12288,%ch;
    selp.u32 %i,%i,%j,%p;
    selp.u64 %b,%h,%x,%p;
    mul.wide.u32 %a,%i,4;
    add.u64 %a,%b,%a;
    ld.global.f32 %v,[%a];
    st.global.f32 [%dst],%v;
    add.u64 %dst,%dst,32768;
    add.u32 %l,%l,1;
    setp.lt.u32 %p,%l,3;
    @%p bra cc_loop;
    ret;
}
"""

RECUR_ROWS = """
// One warp per (V head, value channel). Keep four state elements per lane
// over the window. Same dot products, reduction tree and scale as gdn2.
.visible .entry recur_rows(
    .param .u64 ps,.param .u64 pq,.param .u64 pv,.param .u64 pg,
    .param .u64 po,.param .u32 pm)
{
    .reg .pred %p,%plane0;
    .reg .f32 %k<4>,%q<4>,%c<4>,%decay,%gv,%beta,%dot,%other,%dj,%vv,%scale,%inv;
    .reg .u32 %tx,%warp,%lane,%head,%qk,%j,%t,%m;
    .reg .u64 %srow,%qb,%kb,%vb,%ob,%gb,%addr;
    ld.param.u64 %srow,[ps];
    ld.param.u64 %qb,[pq];
    ld.param.u64 %vb,[pv];
    ld.param.u64 %gb,[pg];
    ld.param.u64 %ob,[po];
    ld.param.u32 %m,[pm];
    mov.u32 %tx,%tid.x;
    mov.u32 %warp,%ctaid.x;
    shr.u32 %j,%tx,5;
    mad.lo.u32 %j,%warp,4,%j;
    shr.u32 %head,%j,7;
    and.b32 %lane,%tx,31;
    setp.eq.u32 %plane0,%lane,0;
    and.b32 %qk,%head,15;
    mad.lo.u32 %qk,%qk,32,%lane;
    mul.wide.u32 %addr,%qk,16;
    add.u64 %qb,%qb,%addr;
    add.u64 %kb,%qb,8192;
    mul.wide.u32 %addr,%j,4;
    add.u64 %vb,%vb,%addr;
    add.u64 %ob,%ob,%addr;
    mul.wide.u32 %addr,%head,4;
    add.u64 %gb,%gb,%addr;
    mad.lo.u32 %j,%j,32,%lane;
    mul.wide.u32 %addr,%j,16;
    add.u64 %srow,%srow,%addr;
    ld.global.v4.f32 {%c0,%c1,%c2,%c3},[%srow];
    sqrt.rn.f32 %inv,0f43000000;
    div.rn.f32 %scale,0f3f800000,%inv;
    mov.u32 %t,0;
rr_loop:
    ld.global.v4.f32 {%k0,%k1,%k2,%k3},[%kb];
    ld.global.v4.f32 {%q0,%q1,%q2,%q3},[%qb];
    ld.global.f32 %gv,[%gb];
    ld.global.f32 %beta,[%gb+128];
    ld.global.f32 %vv,[%vb];
    mul.f32 %decay, %gv, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %decay, %decay;
    mul.f32 %c0, %c0, %decay;
    mul.f32 %c1, %c1, %decay;
    mul.f32 %c2, %c2, %decay;
    mul.f32 %c3, %c3, %decay;
    mul.f32 %dot, %c0, %k0;
    fma.rn.f32 %dot, %c1, %k1, %dot;
    fma.rn.f32 %dot, %c2, %k2, %dot;
    fma.rn.f32 %dot, %c3, %k3, %dot;
@sum bfly %dot %other 0xffffffff
    sub.f32 %dj, %vv, %dot;
    mul.f32 %dj, %dj, %beta;
    fma.rn.f32 %c0, %k0, %dj, %c0;
    fma.rn.f32 %c1, %k1, %dj, %c1;
    fma.rn.f32 %c2, %k2, %dj, %c2;
    fma.rn.f32 %c3, %k3, %dj, %c3;
    mul.f32 %dot, %c0, %q0;
    fma.rn.f32 %dot, %c1, %q1, %dot;
    fma.rn.f32 %dot, %c2, %q2, %dot;
    fma.rn.f32 %dot, %c3, %q3, %dot;
@sum bfly %dot %other 0xffffffff
    mul.f32 %dot, %dot, %scale;
    @%plane0 st.global.f32 [%ob],%dot;
    add.u64 %qb,%qb,16384;
    add.u64 %kb,%kb,16384;
    add.u64 %ob,%ob,16384;
    add.u64 %vb,%vb,16384;
    add.u64 %gb,%gb,256;
    add.u32 %t,%t,1;
    setp.lt.u32 %p,%t,%m;
    @%p bra rr_loop;
    st.global.v4.f32 [%srow],{%c0,%c1,%c2,%c3};
    ret;
}
"""

DELTA_FUSED = """
// Decode, fixed layout: 32 Q/K heads followed by 32 V heads. Z is untouched.
// A thread owns all three history entries for its channel.
.visible .entry delta_fused(
    .param .u64 px, .param .u64 ph, .param .u64 pw, .param .f32 peps)
{
    .reg .pred %p;
    .reg .u32 %tx,%cta,%ch,%off,%i;
    .reg .u64 %x,%h,%w,%a;
    .reg .f32 %v,%v0,%v1,%v2,%f,%s,%e,%sum,%eps,%inv;
    .shared .align 4 .f32 sums[128];
    ld.param.u64 %x,[px];
    ld.param.u64 %h,[ph];
    ld.param.u64 %w,[pw];
    ld.param.f32 %eps,[peps];
    mov.u32 %tx,%tid.x;
    mov.u32 %cta,%ctaid.x;
    mad.lo.u32 %ch,%cta,128,%tx;
    mul.wide.u32 %a,%ch,4;
    add.u64 %x,%x,%a;
    add.u64 %h,%h,%a;
    mul.wide.u32 %a,%ch,16;
    add.u64 %w,%w,%a;
    ld.global.f32 %v,[%x];
    ld.global.f32 %v0,[%h];
    ld.global.f32 %v1,[%h+32768];
    ld.global.f32 %v2,[%h+65536];
    st.global.f32 [%h],%v1;
    st.global.f32 [%h+32768],%v2;
    st.global.f32 [%h+65536],%v;
    mov.f32 %s,0f00000000;
    ld.global.f32 %f,[%w];
    fma.rn.f32 %s,%f,%v0,%s;
    ld.global.f32 %f,[%w+4];
    fma.rn.f32 %s,%f,%v1,%s;
    ld.global.f32 %f,[%w+8];
    fma.rn.f32 %s,%f,%v2,%s;
    ld.global.f32 %f,[%w+12];
    fma.rn.f32 %s,%f,%v,%s;
    neg.f32 %e,%s;
    mul.f32 %e,%e,0f3fb8aa3b;
    ex2.approx.ftz.f32 %e,%e;
    add.f32 %e,%e,0f3f800000;
    div.rn.f32 %s,%s,%e;
    setp.ge.u32 %p,%cta,32;
    @%p bra df_store;
    mov.u32 %off,sums;
    mad.lo.u32 %off,%tx,4,%off;
    mul.rn.f32 %v,%s,%s;
    st.shared.f32 [%off],%v;
    bar.sync 0;
    setp.ne.u32 %p,%tx,0;
    @%p bra df_scale;
    mov.f32 %sum,0f00000000;
    mov.u32 %i,0;
df_loop:
    ld.shared.f32 %v,[%off];
    add.rn.f32 %sum,%sum,%v;
    add.u32 %off,%off,4;
    add.u32 %i,%i,1;
    setp.lt.u32 %p,%i,128;
    @%p bra df_loop;
    add.rn.f32 %sum,%sum,%eps;
    sqrt.rn.f32 %inv,%sum;
    div.rn.f32 %inv,0f3f800000,%inv;
    st.shared.f32 [sums],%inv;
df_scale:
    bar.sync 0;
    ld.shared.f32 %inv,[sums];
    mul.rn.f32 %s,%s,%inv;
df_store:
    st.global.f32 [%x],%s;
    ret;
}
"""

RMS_HEAD = """.visible .entry {name}(
    .param .u64 po,.param .u64 pz,.param .u64 pn,.param .f32 peps)
{{
    .shared .align 16 .f32 gred[4];
    .reg .pred %plane0;
    .reg .f32 %c<4>,%other,%ov,%sum,%nw,%zv,%part,%inv,%one,%eps;
    .reg .u32 %tx,%warp,%lane,%head,%u0,%u1,%d,%t;
    .reg .u64 %zb,%ob,%nb,%addr,%t64;
    ld.param.u64 %ob,[po];
    ld.param.u64 %zb,[pz];
    ld.param.u64 %nb,[pn];
    ld.param.f32 %eps,[peps];
    mov.u32 %d,128;
    mov.f32 %one,0f3f800000;
    mov.u32 %tx,%tid.x;
    shr.u32 %warp,%tx,5;
    and.b32 %lane,%tx,31;
    setp.eq.u32 %plane0,%lane,0;
    mov.u32 %head,%ctaid.x;
    mov.u32 %t,%ctaid.y;
    mul.wide.u32 %addr,%head,512;
    add.u64 %ob,%ob,%addr;
    add.u64 %zb,%zb,%addr;
    mul.wide.u32 %addr,%t,16384;
    add.u64 %ob,%ob,%addr;
    mul.wide.u32 %addr,%t,49152;
    add.u64 %zb,%zb,%addr;
    mul.wide.u32 %addr,%tx,4;
    add.u64 %t64,%ob,%addr;
    ld.global.f32 %ov,[%t64];
    mul.f32 %sum, %ov, %ov;
    shfl.sync.bfly.b32 %other, %sum, 16, 31, 0xffffffff;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, 0xffffffff;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, 0xffffffff;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, 0xffffffff;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, 0xffffffff;
    add.f32 %sum, %sum, %other;
    mov.u32 %u0, gred;
    shl.b32 %u1, %warp, 2;
    add.u32 %u0, %u0, %u1;
    @%plane0 st.shared.f32 [%u0], %sum;
    bar.sync 1, 128;
    mov.u32 %u0, gred;
    ld.shared.v4.f32 {{%c0, %c1, %c2, %c3}}, [%u0];
    add.f32 %sum, %c0, %c1;
    add.f32 %sum, %sum, %c2;
    add.f32 %sum, %sum, %c3;
    cvt.rn.f32.u32 %inv, %d;
    div.rn.f32 %sum, %sum, %inv;
    add.f32 %sum, %sum, %eps;
    sqrt.rn.f32 %inv, %sum;
    div.rn.f32 %inv, %one, %inv;
    mul.wide.u32 %addr, %tx, 4;
    add.u64 %t64, %nb, %addr;
    ld.global.f32 %nw, [%t64];
    add.u64 %t64, %zb, %addr;
    ld.global.f32 %zv, [%t64];
    neg.f32 %part, %zv;
    mul.f32 %part, %part, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %part, %part;
    add.f32 %part, %part, %one;
"""

RMS_TAIL = """    mul.f32 %ov, %ov, %inv;
    mul.f32 %ov, %ov, %nw;
    mul.f32 %ov, %ov, %part;
    add.u64 %t64, %ob, %addr;
    st.global.f32 [%t64], %ov;
    ret;
}
"""


def rms_gate(name, silu):
    """RMS norm từng head (d = 128) của `o`, nhân `norm` và cổng."""
    out = RMS_HEAD.format(name=name)
    out += "    div.rn.f32 %part, %one, %part;\n"
    if silu:
        out += "    mul.f32 %part, %part, %zv;\n"
    return out + RMS_TAIL


GATE_NOTE = """
// gdn2 epilogue. Preserve sigmoid(z) as implemented in gemv.ptx.
"""

if __name__ == "__main__":
    write(
        "delta.ptx",
        "// Generated by gen_delta.py. Do not edit by hand.\n"
        + "".join(fill(text) for text in (CONV_ROWS, CONV_COMMIT, RECUR_ROWS))
        + GATE_NOTE
        + rms_gate("rms_gate", False)
        + fill(DELTA_FUSED),
    )
