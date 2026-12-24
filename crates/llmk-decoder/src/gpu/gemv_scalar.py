"""Nhân ma trận với vector, một block mỗi hàng, và giải lượng tử ra f16.

- `gemv`, `gemv_rows`: trọng số f16 hoặc f32; bản `_rows` thêm trục token `ctaid.y`.
- `dequant`: Q4_K/Q6_K ra f16.
- `q4gemv`, `q6gemv`: đọc thẳng byte lượng tử. Đường nóng dùng bản trong `gemv2_vec.py`.
"""

GEMV = """
?!rows|.visible .entry gemv(
?rows|// Step A2: gemv with one token per ctaid.y (x row stride pxs, y row stride pys, in f32).
?rows|.visible .entry gemv_rows(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 pcols,
?!rows|    .param .u32 pesz
?rows|    .param .u32 pesz,
?rows|    .param .u32 pxs,
?rows|    .param .u32 pys
)
{
    .reg .pred %p, %in, %is16, %is32, %p16, %p32;
    .reg .b16 %h;
    .reg .f32 %acc, %wv, %xv, %other, %part;
    .reg .u32 %tx, %lane, %wid, %col, %cols, %esz, %i, %rounds, %soff, %mask;
    .reg .u64 %w, %x, %y, %row, %addr, %xaddr, %stride;
?rows|    .reg .u32 %xs, %ys, %ty;
?rows|    .reg .u64 %toff;
    .shared .align 4 .b8 smem[16];

    ld.param.u64 %w, [pw];
    ld.param.u64 %x, [px];
    ld.param.u64 %y, [py];
    ld.param.u32 %cols, [pcols];
    ld.param.u32 %esz, [pesz];
?rows|    ld.param.u32 %xs, [pxs];
?rows|    ld.param.u32 %ys, [pys];
?rows|    mov.u32 %ty, %ctaid.y;
?rows|    mul.lo.u32 %xs, %xs, %ty;
?rows|    mul.wide.u32 %toff, %xs, 4;
?rows|    add.u64 %x, %x, %toff;
?rows|    mul.lo.u32 %ys, %ys, %ty;
?rows|    mul.wide.u32 %toff, %ys, 4;
?rows|    add.u64 %y, %y, %toff;

    mov.u32 %tx, %tid.x;
    and.b32 %lane, %tx, 31;
    shr.u32 %wid, %tx, 5;
    cvt.u64.u32 %row, %ctaid.x;
    mov.u32 %mask, 0xffffffff;

    setp.ge.u32 %p, %tx, 4;
    @%p bra smem_ready;
    mov.u32 %soff, smem;
    mul.lo.u32 %col, %tx, 4;
    add.u32 %soff, %soff, %col;
    mov.f32 %part, 0f00000000;
    st.shared.f32 [%soff], %part;
smem_ready:
    bar.sync 0;

    mul.wide.u32 %stride, %cols, %esz;
    mul.lo.u64 %addr, %row, %stride;
    add.u64 %w, %w, %addr;

    mov.f32 %acc, 0f00000000;
    add.u32 %rounds, %cols, 127;
    shr.u32 %rounds, %rounds, 7;
    mov.u32 %i, 0;
    setp.eq.u32 %is16, %esz, 2;
    not.pred %is32, %is16;

loop:
    setp.ge.u32 %p, %i, %rounds;
    @%p bra reduce;
    mul.lo.u32 %col, %i, 128;
    add.u32 %col, %col, %tx;
    setp.lt.u32 %in, %col, %cols;
    and.pred %p16, %in, %is16;
    and.pred %p32, %in, %is32;

    mul.wide.u32 %addr, %col, %esz;
    add.u64 %addr, %w, %addr;
    mov.f32 %wv, 0f00000000;
    @%p16 ld.global.b16 %h, [%addr];
    @%p16 cvt.f32.f16 %wv, %h;
    @%p32 ld.global.f32 %wv, [%addr];

    mul.wide.u32 %xaddr, %col, 4;
    add.u64 %xaddr, %x, %xaddr;
    mov.f32 %xv, 0f00000000;
    @%in ld.global.f32 %xv, [%xaddr];
    @%in fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %i, %i, 1;
    bra loop;

reduce:
@sum down %acc %other %mask

    setp.ne.u32 %p, %lane, 0;
    @%p bra after_store;
    mov.u32 %soff, smem;
    mul.lo.u32 %col, %wid, 4;
    add.u32 %soff, %soff, %col;
    st.shared.f32 [%soff], %acc;
after_store:
    bar.sync 0;

    setp.ne.u32 %p, %tx, 0;
    @%p bra done;
    mov.u32 %soff, smem;
    ld.shared.f32 %acc, [%soff];
    add.u32 %soff, %soff, 4;
    ld.shared.f32 %part, [%soff];
    add.f32 %acc, %acc, %part;
    add.u32 %soff, %soff, 4;
    ld.shared.f32 %part, [%soff];
    add.f32 %acc, %acc, %part;
    add.u32 %soff, %soff, 4;
    ld.shared.f32 %part, [%soff];
    add.f32 %acc, %acc, %part;
    mul.lo.u64 %addr, %row, 4;
    add.u64 %addr, %y, %addr;
    st.global.f32 [%addr], %acc;
done:
    ret;
}
"""

DEQUANT = """
// kind 0 = Q4_K (144 byte -> 256 f16), kind 1 = Q6_K (210 byte -> 256 f16).
// One 256-thread block per quant block. Layout matches q4k.rs / q6k.rs.
.visible .entry dequant(
    .param .u64 psrc,
    .param .u64 pdst,
    .param .u32 pkind
)
{
    .reg .pred %pq6, %phi, %pge, %pgrp;
    .reg .b16 %h;
    .reg .f32 %d, %dmin, %w, %scf, %mnf, %nibf, %sub, %sf, %qf;
    .reg .u32 %tx, %kind, %chunk, %within, %is, %j, %l, %qoff, %qidx;
    .reg .u32 %off, %b0, %b1, %b2, %sc, %mn, %nib, %half, %local, %group;
    .reg .u32 %qlat, %qh, %bits, %si, %ss;
    .reg .u64 %src, %dst, %bid, %base, %addr, %out, %stride, %tx64;

    ld.param.u64 %src, [psrc];
    ld.param.u64 %dst, [pdst];
    ld.param.u32 %kind, [pkind];
    mov.u32 %tx, %tid.x;
    cvt.u64.u32 %bid, %ctaid.x;

    setp.eq.u32 %pq6, %kind, 1;
    @%pq6 bra q6;

    mov.u64 %stride, 144;
    mul.lo.u64 %addr, %bid, %stride;
    add.u64 %base, %src, %addr;
    ld.global.b16 %h, [%base];
    cvt.f32.f16 %d, %h;
    add.u64 %addr, %base, 2;
    ld.global.b16 %h, [%addr];
    cvt.f32.f16 %dmin, %h;

    shr.u32 %chunk, %tx, 6;
    and.b32 %within, %tx, 63;
    shl.b32 %is, %chunk, 1;
    and.b32 %l, %within, 31;
    shl.b32 %qoff, %chunk, 5;
    add.u32 %qidx, %qoff, %l;
    add.u32 %qidx, %qidx, 16;
    cvt.u64.u32 %addr, %qidx;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %b0, [%addr];
    and.b32 %b0, %b0, 255;
    setp.ge.u32 %phi, %within, 32;
    mov.u32 %j, %is;
    @%phi add.u32 %j, %is, 1;
    @%phi shr.u32 %nib, %b0, 4;
    @!%phi and.b32 %nib, %b0, 15;

    setp.ge.u32 %pge, %j, 4;
    @%pge bra q4_hi;
    add.u32 %off, %j, 4;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %b0, [%addr];
    and.b32 %sc, %b0, 63;
    add.u32 %off, %j, 8;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %b1, [%addr];
    and.b32 %mn, %b1, 63;
    bra q4_val;
q4_hi:
    add.u32 %off, %j, 8;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %b0, [%addr];
    and.b32 %b0, %b0, 255;
    sub.u32 %off, %j, 0;
    add.u32 %off, %j, 4;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %b1, [%addr];
    and.b32 %b1, %b1, 255;
    sub.u32 %off, %j, 4;
    add.u32 %off, %off, 4;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %b2, [%addr];
    and.b32 %b2, %b2, 255;
    and.b32 %sc, %b0, 15;
    shr.u32 %bits, %b2, 6;
    shl.b32 %bits, %bits, 4;
    or.b32 %sc, %sc, %bits;
    shr.u32 %mn, %b0, 4;
    shr.u32 %bits, %b1, 6;
    shl.b32 %bits, %bits, 4;
    or.b32 %mn, %mn, %bits;
q4_val:
    cvt.rn.f32.u32 %scf, %sc;
    cvt.rn.f32.u32 %mnf, %mn;
    cvt.rn.f32.u32 %nibf, %nib;
    mul.f32 %w, %d, %scf;
    mul.f32 %w, %w, %nibf;
    mul.f32 %sub, %dmin, %mnf;
    sub.f32 %w, %w, %sub;
    bra store;

q6:
    mov.u64 %stride, 210;
    mul.lo.u64 %addr, %bid, %stride;
    add.u64 %base, %src, %addr;
    add.u64 %addr, %base, 208;
    ld.global.b16 %h, [%addr];
    cvt.f32.f16 %d, %h;

    shr.u32 %half, %tx, 7;
    and.b32 %local, %tx, 127;
    shr.u32 %group, %local, 5;
    and.b32 %l, %local, 31;
    shl.b32 %qlat, %half, 6;
    and.b32 %bits, %group, 1;
    mul.lo.u32 %bits, %bits, 32;
    add.u32 %qlat, %qlat, %bits;
    add.u32 %qlat, %qlat, %l;
    cvt.u64.u32 %addr, %qlat;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %b0, [%addr];
    and.b32 %b0, %b0, 255;
    setp.ge.u32 %pgrp, %group, 2;
    @%pgrp shr.u32 %nib, %b0, 4;
    @!%pgrp and.b32 %nib, %b0, 15;

    shl.b32 %qh, %half, 5;
    add.u32 %qh, %qh, 128;
    add.u32 %qh, %qh, %l;
    cvt.u64.u32 %addr, %qh;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %b1, [%addr];
    and.b32 %b1, %b1, 255;
    shl.b32 %bits, %group, 1;
    shr.u32 %bits, %b1, %bits;
    and.b32 %bits, %bits, 3;
    shl.b32 %bits, %bits, 4;
    or.b32 %nib, %nib, %bits;
    sub.s32 %ss, %nib, 32;
    cvt.rn.f32.s32 %qf, %ss;

    shr.u32 %si, %tx, 4;
    add.u32 %si, %si, 192;
    cvt.u64.u32 %addr, %si;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %b2, [%addr];
    and.b32 %b2, %b2, 255;
    shl.b32 %b2, %b2, 24;
    shr.s32 %ss, %b2, 24;
    cvt.rn.f32.s32 %sf, %ss;
    mul.f32 %w, %d, %sf;
    mul.f32 %w, %w, %qf;

store:
    cvt.rn.f16.f32 %h, %w;
    mov.u64 %stride, 512;
    mul.lo.u64 %out, %bid, %stride;
    cvt.u64.u32 %tx64, %tx;
    mov.u64 %stride, 2;
    mul.lo.u64 %addr, %tx64, %stride;
    add.u64 %out, %out, %addr;
    add.u64 %out, %dst, %out;
    st.global.b16 [%out], %h;
    ret;
}
"""

Q4GEMV = """
// One warp per row. sum (d*s*q - dmin*m) * x, factored inside each group of 32.
.visible .entry q4gemv(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 pcols
)
{
    .reg .pred %p0, %podd, %pge;
    .reg .b16 %h;
    .reg .f32 %acc, %d, %dmin, %xv, %prod, %other, %sump, %sumx, %scf, %mnf;
    .reg .u32 %lane, %col, %cols, %g, %b, %nblocks, %nib, %sc, %mn, %off, %byte, %bits, %mask;
    .reg .u64 %w, %x, %y, %row, %base, %addr, %stride;

    ld.param.u64 %w, [pw];
    ld.param.u64 %x, [px];
    ld.param.u64 %y, [py];
    ld.param.u32 %cols, [pcols];
    mov.u32 %lane, %tid.x;
    mov.u32 %mask, 0xffffffff;
    cvt.u64.u32 %row, %ctaid.x;
    shr.u32 %nblocks, %cols, 8;
    mul.lo.u32 %off, %nblocks, 144;
    cvt.u64.u32 %stride, %off;
    mul.lo.u64 %addr, %row, %stride;
    add.u64 %w, %w, %addr;
    mov.f32 %acc, 0f00000000;
    mov.u32 %b, 0;

q4_blocks:
    setp.ge.u32 %p0, %b, %nblocks;
    @%p0 bra q4_write;
    mul.lo.u32 %off, %b, 144;
    cvt.u64.u32 %addr, %off;
    add.u64 %base, %w, %addr;
    ld.global.b16 %h, [%base];
    cvt.f32.f16 %d, %h;
    add.u64 %addr, %base, 2;
    ld.global.b16 %h, [%addr];
    cvt.f32.f16 %dmin, %h;
    mov.u32 %g, 0;

q4_groups:
    setp.ge.u32 %p0, %g, 8;
    @%p0 bra q4_next_block;
    shr.u32 %off, %g, 1;
    mul.lo.u32 %off, %off, 32;
    add.u32 %off, %off, %lane;
    add.u32 %off, %off, 16;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %byte, [%addr];
    and.b32 %byte, %byte, 255;
    and.b32 %nib, %g, 1;
    setp.ne.u32 %podd, %nib, 0;
    @%podd shr.u32 %nib, %byte, 4;
    @!%podd and.b32 %nib, %byte, 15;
    shl.b32 %col, %b, 8;
    shl.b32 %off, %g, 5;
    add.u32 %col, %col, %off;
    add.u32 %col, %col, %lane;
    mul.wide.u32 %addr, %col, 4;
    add.u64 %addr, %x, %addr;
    ld.global.f32 %xv, [%addr];
    cvt.rn.f32.u32 %prod, %nib;
    mul.f32 %prod, %prod, %xv;
    mov.f32 %sump, %prod;
@sum down %sump %other %mask
    mov.f32 %sumx, %xv;
@sum down %sumx %other %mask
    setp.ne.u32 %p0, %lane, 0;
    @%p0 bra q4_skip_acc;
    setp.ge.u32 %pge, %g, 4;
    @%pge bra q4_hi;
    add.u32 %off, %g, 4;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %byte, [%addr];
    and.b32 %sc, %byte, 63;
    add.u32 %off, %g, 8;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %byte, [%addr];
    and.b32 %mn, %byte, 63;
    bra q4_val;
q4_hi:
    add.u32 %off, %g, 8;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %byte, [%addr];
    and.b32 %byte, %byte, 255;
    and.b32 %sc, %byte, 15;
    shr.u32 %bits, %byte, 4;
    mov.u32 %mn, %bits;
    sub.u32 %off, %g, 4;
    add.u32 %off, %off, 4;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %byte, [%addr];
    and.b32 %byte, %byte, 255;
    shr.u32 %bits, %byte, 6;
    shl.b32 %bits, %bits, 4;
    or.b32 %sc, %sc, %bits;
    add.u32 %off, %g, 4;
    cvt.u64.u32 %addr, %off;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %byte, [%addr];
    and.b32 %byte, %byte, 255;
    shr.u32 %bits, %byte, 6;
    shl.b32 %bits, %bits, 4;
    or.b32 %mn, %mn, %bits;
q4_val:
    cvt.rn.f32.u32 %scf, %sc;
    cvt.rn.f32.u32 %mnf, %mn;
    mul.f32 %prod, %d, %scf;
    mul.f32 %prod, %prod, %sump;
    mul.f32 %other, %dmin, %mnf;
    mul.f32 %other, %other, %sumx;
    sub.f32 %prod, %prod, %other;
    add.f32 %acc, %acc, %prod;
q4_skip_acc:
    add.u32 %g, %g, 1;
    bra q4_groups;

q4_next_block:
    add.u32 %b, %b, 1;
    bra q4_blocks;

q4_write:
    setp.ne.u32 %p0, %lane, 0;
    @%p0 bra q4_done;
    mul.lo.u64 %addr, %row, 4;
    add.u64 %addr, %y, %addr;
    st.global.f32 [%addr], %acc;
q4_done:
    ret;
}
"""

Q6GEMV = """
// One warp per row. w = d * scale * (q - 32), summed in f32. No f16 matrix.
.visible .entry q6gemv(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 pcols
)
{
    .reg .pred %p0, %pgrp;
    .reg .b16 %h;
    .reg .f32 %acc, %d, %xv, %prod, %other, %sump, %sf, %qf;
    .reg .u32 %lane, %col, %cols, %g, %b, %nblocks, %li, %half, %local, %group, %l;
    .reg .u32 %qlat, %bits, %nib, %qh, %si, %byte, %mask, %off, %ss;
    .reg .u64 %w, %x, %y, %row, %base, %addr, %stride;

    ld.param.u64 %w, [pw];
    ld.param.u64 %x, [px];
    ld.param.u64 %y, [py];
    ld.param.u32 %cols, [pcols];
    mov.u32 %lane, %tid.x;
    mov.u32 %mask, 0xffffffff;
    cvt.u64.u32 %row, %ctaid.x;
    shr.u32 %nblocks, %cols, 8;
    mul.lo.u32 %off, %nblocks, 210;
    cvt.u64.u32 %stride, %off;
    mul.lo.u64 %addr, %row, %stride;
    add.u64 %w, %w, %addr;
    mov.f32 %acc, 0f00000000;
    mov.u32 %b, 0;

q6_blocks:
    setp.ge.u32 %p0, %b, %nblocks;
    @%p0 bra q6_write;
    mul.lo.u32 %off, %b, 210;
    cvt.u64.u32 %addr, %off;
    add.u64 %base, %w, %addr;
    add.u64 %addr, %base, 208;
    ld.global.b16 %h, [%addr];
    cvt.f32.f16 %d, %h;
    mov.u32 %g, 0;

q6_groups:
    setp.ge.u32 %p0, %g, 8;
    @%p0 bra q6_next_block;
    shl.b32 %li, %g, 5;
    add.u32 %li, %li, %lane;
    shr.u32 %half, %li, 7;
    and.b32 %local, %li, 127;
    shr.u32 %group, %local, 5;
    and.b32 %l, %local, 31;
    shl.b32 %qlat, %half, 6;
    and.b32 %bits, %group, 1;
    mul.lo.u32 %bits, %bits, 32;
    add.u32 %qlat, %qlat, %bits;
    add.u32 %qlat, %qlat, %l;
    cvt.u64.u32 %addr, %qlat;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %byte, [%addr];
    and.b32 %byte, %byte, 255;
    setp.ge.u32 %pgrp, %group, 2;
    @%pgrp shr.u32 %nib, %byte, 4;
    @!%pgrp and.b32 %nib, %byte, 15;
    shl.b32 %qh, %half, 5;
    add.u32 %qh, %qh, 128;
    add.u32 %qh, %qh, %l;
    cvt.u64.u32 %addr, %qh;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %byte, [%addr];
    and.b32 %byte, %byte, 255;
    shl.b32 %bits, %group, 1;
    shr.u32 %bits, %byte, %bits;
    and.b32 %bits, %bits, 3;
    shl.b32 %bits, %bits, 4;
    or.b32 %nib, %nib, %bits;
    sub.s32 %ss, %nib, 32;
    cvt.rn.f32.s32 %qf, %ss;
    shr.u32 %si, %li, 4;
    add.u32 %si, %si, 192;
    cvt.u64.u32 %addr, %si;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %byte, [%addr];
    and.b32 %byte, %byte, 255;
    shl.b32 %byte, %byte, 24;
    shr.s32 %ss, %byte, 24;
    cvt.rn.f32.s32 %sf, %ss;
    mul.f32 %prod, %d, %sf;
    mul.f32 %prod, %prod, %qf;
    shl.b32 %col, %b, 8;
    add.u32 %col, %col, %li;
    mul.wide.u32 %addr, %col, 4;
    add.u64 %addr, %x, %addr;
    ld.global.f32 %xv, [%addr];
    mul.f32 %prod, %prod, %xv;
    mov.f32 %sump, %prod;
@sum down %sump %other %mask
    setp.ne.u32 %p0, %lane, 0;
    @%p0 bra q6_skip_acc;
    add.f32 %acc, %acc, %sump;
q6_skip_acc:
    add.u32 %g, %g, 1;
    bra q6_groups;

q6_next_block:
    add.u32 %b, %b, 1;
    bra q6_blocks;

q6_write:
    setp.ne.u32 %p0, %lane, 0;
    @%p0 bra q6_done;
    mul.lo.u64 %addr, %row, 4;
    add.u64 %addr, %y, %addr;
    st.global.f32 [%addr], %acc;
q6_done:
    ret;
}
"""
