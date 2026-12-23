"""Sinh host.ptx: kernel đọc và ghi thẳng RAM ghim của host.

- `host_copy`: chép giữa RAM ghim và card bằng chính stream tính. `cuMemcpyHtoDAsync` xếp hàng ở bộ
  chép PCIe, sau các lệnh chép expert đang chờ ở đó; kernel này thì không.
- `relay_out`, `relay_in`: một token decode nhờ CPU tính expert trượt mà không dừng stream. Card ghi
  kết quả router và `x` vào hộp thư trong RAM rồi dựng cờ; tới lúc cần, card tự đọc cờ của host.
- `pick_out`, `pick_in`: cùng cách đó cho attention sparse, CPU chọn khối từ khoá và query indexer.
- `kv_put`: K/V mới vào hàng của token (vị trí đọc trên card) và về RAM ghim.

Chạy cạnh host.ptx.
"""
from pathlib import Path

COPY = """
// One thread per 16 bytes: dst[i] = src[i] for n 32-bit words. src is pinned host memory; src and
// dst are 16-byte aligned. The last thread copies the 1-3 leftover words one by one.
.visible .entry host_copy(.param .u64 psrc, .param .u64 pdst, .param .u32 pn)
{
    .reg .pred %p;
    .reg .u32 %i, %t, %n, %left, %a, %b, %c, %d;
    .reg .u64 %src, %dst, %off;
    mov.u32 %i, %ctaid.x;
    mov.u32 %t, %ntid.x;
    mul.lo.u32 %i, %i, %t;
    mov.u32 %t, %tid.x;
    add.u32 %i, %i, %t;
    ld.param.u32 %n, [pn];
    shl.b32 %t, %i, 2;
    setp.ge.u32 %p, %t, %n;
    @%p bra DONE;
    sub.u32 %left, %n, %t;
    ld.param.u64 %src, [psrc];
    ld.param.u64 %dst, [pdst];
    mul.wide.u32 %off, %i, 16;
    add.u64 %src, %src, %off;
    add.u64 %dst, %dst, %off;
    setp.lt.u32 %p, %left, 4;
    @%p bra TAIL;
    ld.global.v4.u32 {%a, %b, %c, %d}, [%src];
    st.global.v4.u32 [%dst], {%a, %b, %c, %d};
    bra DONE;
TAIL:
    ld.global.u32 %a, [%src];
    st.global.u32 [%dst], %a;
    setp.lt.u32 %p, %left, 2;
    @%p bra DONE;
    ld.global.u32 %a, [%src+4];
    st.global.u32 [%dst+4], %a;
    setp.lt.u32 %p, %left, 3;
    @%p bra DONE;
    ld.global.u32 %a, [%src+8];
    st.global.u32 [%dst+8], %a;
DONE:
    ret;
}
"""

OUT = """
// One block of 512 threads. Copies the router row (32 words) and x (2048 f32) to the host mailbox,
// then raises the flag with the token number in cell[0]: slot = [flag | 60 bytes | row 128 bytes | x].
.visible .entry relay_out(.param .u64 pslot, .param .u64 prow, .param .u64 px, .param .u64 pcell)
{
    .reg .pred %p;
    .reg .u32 %t, %seq, %a, %b, %c, %d;
    .reg .u64 %slot, %src, %dst, %off;
    mov.u32 %t, %tid.x;
    mul.wide.u32 %off, %t, 16;
    ld.param.u64 %slot, [pslot];
    ld.param.u64 %src, [px];
    add.u64 %src, %src, %off;
    add.u64 %dst, %slot, %off;
    ld.global.v4.u32 {%a, %b, %c, %d}, [%src];
    st.global.v4.u32 [%dst+192], {%a, %b, %c, %d};
    setp.ge.u32 %p, %t, 8;
    @%p bra COPIED;
    ld.param.u64 %src, [prow];
    add.u64 %src, %src, %off;
    ld.global.v4.u32 {%a, %b, %c, %d}, [%src];
    st.global.v4.u32 [%dst+64], {%a, %b, %c, %d};
COPIED:
    membar.sys;
    bar.sync 0;
    setp.ne.u32 %p, %t, 0;
    @%p bra DONE;
    ld.param.u64 %src, [pcell];
    ld.global.u32 %seq, [%src];
    st.volatile.global.u32 [%slot], %seq;
    membar.sys;
DONE:
    ret;
}
"""

IN = """
// One block of 512 threads. When the router row has misses (row[24] < 8), waits until the host flag
// equals seq = cell[0], then y[i] += slot.y[i]. slot = [flag | late | 56 bytes | y 2048 f32]. After
// plimit reads without an answer it writes late = seq and leaves y alone; the host fails the token.
// It also sets cell[1] = seq, so later layers of the same token do not wait again.
.visible .entry relay_in(
    .param .u64 pslot, .param .u64 prow, .param .u64 py, .param .u64 pcell, .param .u32 plimit
)
{
    .reg .pred %p;
    .reg .u32 %t, %seq, %v, %n, %limit;
    .reg .f32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;
    .reg .u64 %slot, %row, %y, %off, %cell;
    ld.param.u64 %row, [prow];
    ld.global.u32 %v, [%row+96];
    setp.ge.u32 %p, %v, 8;
    @%p bra DONE;
    mov.u32 %t, %tid.x;
    ld.param.u64 %slot, [pslot];
    ld.param.u64 %cell, [pcell];
    ld.global.u32 %seq, [%cell];
    setp.ne.u32 %p, %t, 0;
    @%p bra READY;
    ld.global.u32 %v, [%cell+4];
    setp.eq.u32 %p, %v, %seq;
    @%p bra LATE;
    ld.param.u32 %limit, [plimit];
    mov.u32 %n, 0;
SPIN:
    ld.volatile.global.u32 %v, [%slot];
    setp.eq.u32 %p, %v, %seq;
    @%p bra READY;
    add.u32 %n, %n, 1;
    setp.lt.u32 %p, %n, %limit;
    @%p bra SPIN;
    st.global.u32 [%cell+4], %seq;
LATE:
    st.volatile.global.u32 [%slot+4], %seq;
    membar.sys;
READY:
    bar.sync 0;
    ld.volatile.global.u32 %v, [%slot];
    setp.ne.u32 %p, %v, %seq;
    @%p bra DONE;
    mul.wide.u32 %off, %t, 16;
    add.u64 %slot, %slot, %off;
    ld.param.u64 %y, [py];
    add.u64 %y, %y, %off;
    ld.volatile.global.v4.f32 {%a0, %a1, %a2, %a3}, [%slot+64];
    ld.global.v4.f32 {%b0, %b1, %b2, %b3}, [%y];
    add.rn.f32 %b0, %b0, %a0;
    add.rn.f32 %b1, %b1, %a1;
    add.rn.f32 %b2, %b2, %a2;
    add.rn.f32 %b3, %b3, %a3;
    st.global.v4.f32 [%y], {%b0, %b1, %b2, %b3};
DONE:
    ret;
}
"""


KV_PUT = """
// One block of 256 threads. pnew = [K 512 f32 | V 512 f32]. Row r = pos[0]: writes K to pk + r * 2048
// and V to pv + r * 2048, and [K | V | the first pwords (a multiple of 4) words of pidx] to phost.
.visible .entry kv_put(
    .param .u64 pnew, .param .u64 pidx, .param .u64 pk, .param .u64 pv, .param .u64 phost,
    .param .u64 ppos, .param .u32 pwords
)
{
    .reg .pred %p;
    .reg .u32 %t, %n;
    .reg .u64 %src, %dst, %host, %off, %row;
    .reg .f32 %a, %b, %c, %d;
    mov.u32 %t, %tid.x;
    ld.param.u64 %host, [phost];
    mul.wide.u32 %off, %t, 16;
    ld.param.u64 %src, [pnew];
    add.u64 %src, %src, %off;
    ld.global.v4.f32 {%a, %b, %c, %d}, [%src];
    ld.param.u64 %row, [ppos];
    ld.global.u32 %n, [%row];
    mul.wide.u32 %row, %n, 2048;
    setp.lt.u32 %p, %t, 128;
    @%p ld.param.u64 %dst, [pk];
    @!%p ld.param.u64 %dst, [pv];
    @!%p sub.u64 %row, %row, 2048;
    add.u64 %dst, %dst, %row;
    add.u64 %dst, %dst, %off;
    st.global.v4.f32 [%dst], {%a, %b, %c, %d};
    add.u64 %dst, %host, %off;
    st.global.v4.f32 [%dst], {%a, %b, %c, %d};
    ld.param.u32 %n, [pwords];
    shr.u32 %n, %n, 2;
    setp.ge.u32 %p, %t, %n;
    @%p ret;
    ld.param.u64 %src, [pidx];
    add.u64 %src, %src, %off;
    ld.global.v4.f32 {%a, %b, %c, %d}, [%src];
    st.global.v4.f32 [%dst+4096], {%a, %b, %c, %d};
    ret;
}
"""

PICK = """
// One block of 256 threads: 640 f32 at psrc go to slot + 64, then slot[0] = cell[0].
.visible .entry pick_out(.param .u64 psrc, .param .u64 pslot, .param .u64 pcell)
{
    .reg .pred %p;
    .reg .u32 %t, %seq;
    .reg .u64 %src, %slot, %dst, %off;
    .reg .f32 %a, %b, %c, %d;
    mov.u32 %t, %tid.x;
    ld.param.u64 %slot, [pslot];
    setp.ge.u32 %p, %t, 160;
    @%p bra COPIED;
    mul.wide.u32 %off, %t, 16;
    ld.param.u64 %src, [psrc];
    add.u64 %src, %src, %off;
    add.u64 %dst, %slot, %off;
    ld.global.v4.f32 {%a, %b, %c, %d}, [%src];
    st.global.v4.f32 [%dst+64], {%a, %b, %c, %d};
COPIED:
    membar.sys;
    bar.sync 0;
    setp.ne.u32 %p, %t, 0;
    @%p ret;
    ld.param.u64 %src, [pcell];
    ld.global.u32 %seq, [%src];
    st.volatile.global.u32 [%slot], %seq;
    membar.sys;
    ret;
}

// One block of 512 threads. Waits like relay_in until slot[0] = seq = cell[0], then copies 2056 words
// from slot + 64 to pdst. Without an answer: slot[1] = cell[1] = seq and an empty header in pdst.
.visible .entry pick_in(.param .u64 pslot, .param .u64 pdst, .param .u64 pcell, .param .u32 plimit)
{
    .reg .pred %p;
    .reg .u32 %t, %seq, %v, %n, %limit, %a, %b, %c, %d;
    .reg .u64 %slot, %dst, %off, %cell, %src;
    mov.u32 %t, %tid.x;
    ld.param.u64 %slot, [pslot];
    ld.param.u64 %dst, [pdst];
    ld.param.u64 %cell, [pcell];
    ld.global.u32 %seq, [%cell];
    setp.ne.u32 %p, %t, 0;
    @%p bra READY;
    ld.global.u32 %v, [%cell+4];
    setp.eq.u32 %p, %v, %seq;
    @%p bra LATE;
    ld.param.u32 %limit, [plimit];
    mov.u32 %n, 0;
SPIN:
    ld.volatile.global.u32 %v, [%slot];
    setp.eq.u32 %p, %v, %seq;
    @%p bra READY;
    add.u32 %n, %n, 1;
    setp.lt.u32 %p, %n, %limit;
    @%p bra SPIN;
    st.global.u32 [%cell+4], %seq;
LATE:
    st.volatile.global.u32 [%slot+4], %seq;
    membar.sys;
    mov.u32 %v, 0;
    st.global.v4.u32 [%dst], {%v, %v, %v, %v};
READY:
    bar.sync 0;
    ld.volatile.global.u32 %v, [%slot];
    setp.ne.u32 %p, %v, %seq;
    @%p ret;
COPY:
    mul.wide.u32 %off, %t, 16;
    add.u64 %src, %slot, %off;
    ld.volatile.global.v4.u32 {%a, %b, %c, %d}, [%src+64];
    add.u64 %src, %dst, %off;
    st.global.v4.u32 [%src], {%a, %b, %c, %d};
    add.u32 %t, %t, 512;
    setp.lt.u32 %p, %t, 514;
    @%p bra COPY;
    ret;
}
"""


if __name__ == "__main__":
    Path(__file__).with_name("host.ptx").write_text(
        "// Generated by gen_host.py. Do not edit.\n" + COPY + OUT + IN + KV_PUT + PICK,
        encoding="ascii", newline="\n",
    )
