"""Sinh q8.ptx: GEMV đọc thẳng byte Q8_0 (khối 34 byte: scale f16 + 32 int8).

Mỗi trọng số được đổi đúng như lúc ghim F16 cũ (`pack_f16`): f16(f32(d) * q) rồi về f32. Tích
d * q đúng tuyệt đối trong f32 và là bội của 2^-24, nên `cvt.rn.f16.f32` cho cùng bit với
`llmk_cpu::f32_to_f16` với mọi scale hữu hạn (scale NaN/vô cực: bit NaN không bảo đảm).
Thứ tự đọc cột và cộng dồn trùng từng lệnh với bản F16:

- `q8gemv`      ~ `gemv` (gemv.ptx), một block 128 luồng mỗi hàng;
- `q8gemv_rows` ~ `gemv_rows` (gemv.ptx), thêm trục token `ctaid.y`;
- `q8gemv_tile` ~ `gemv_tile2` (rows.ptx, sinh bởi gen_rows.py), 4 hàng × 4 token, cột 2048;
- `q8deq`       giải ra f16 `[rows, cols]` như `pack_f16`, cho đường prefill cần f16.

Chạy: python crates/llmk-decoder/src/gpu/gen_q8.py
"""

from pathlib import Path

# d * q -> f16 -> f32, đúng bit với pack_f16. Vào: %qb (địa chỉ khối), %j (cột trong khối).
LOAD = """    @%in ld.global.b16 %h, [%qb];
    cvt.u64.u32 %jo, %j;
    add.u64 %jo, %qb, %jo;
    mov.u32 %qi, 0;
    @%in ld.global.s8 %qi, [%jo+2];
    cvt.f32.f16 %df, %h;
    cvt.rn.f32.s32 %qf, %qi;
    mul.rn.f32 %wv, %df, %qf;
    cvt.rn.f16.f32 %h, %wv;
    cvt.f32.f16 %wv, %h;
    @!%in mov.f32 %wv, 0f00000000;"""

REDUCE = """reduce:
    shfl.sync.down.b32 %other, %acc, 16, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.down.b32 %other, %acc, 8, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.down.b32 %other, %acc, 4, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.down.b32 %other, %acc, 2, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.down.b32 %other, %acc, 1, 31, %mask;
    add.f32 %acc, %acc, %other;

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


def gemv(rows):
    """`q8gemv` (rows=False) hoặc `q8gemv_rows` (rows=True)."""
    name = "q8gemv_rows" if rows else "q8gemv"
    extra = ",\n    .param .u32 pxs,\n    .param .u32 pys" if rows else ""
    out = [f""".visible .entry {name}(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 pcols{extra}
)
{{
    .reg .pred %p, %in;
    .reg .b16 %h;
    .reg .f32 %acc, %wv, %xv, %other, %part, %df, %qf;
    .reg .u32 %tx, %lane, %wid, %col, %cols, %i, %rounds, %soff, %mask, %j, %qi, %blk;
    .reg .u64 %w, %x, %y, %row, %addr, %xaddr, %stride, %qb, %jo;
    .shared .align 4 .b8 smem[16];

    ld.param.u64 %w, [pw];
    ld.param.u64 %x, [px];
    ld.param.u64 %y, [py];
    ld.param.u32 %cols, [pcols];"""]
    if rows:
        out.append("""    {
    .reg .u32 %xs, %ys, %ty;
    .reg .u64 %toff;
    ld.param.u32 %xs, [pxs];
    ld.param.u32 %ys, [pys];
    mov.u32 %ty, %ctaid.y;
    mul.lo.u32 %xs, %xs, %ty;
    mul.wide.u32 %toff, %xs, 4;
    add.u64 %x, %x, %toff;
    mul.lo.u32 %ys, %ys, %ty;
    mul.wide.u32 %toff, %ys, 4;
    add.u64 %y, %y, %toff;
    }""")
    out.append("""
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

    shr.u32 %blk, %cols, 5;
    mul.wide.u32 %stride, %blk, 34;
    mul.lo.u64 %addr, %row, %stride;
    add.u64 %w, %w, %addr;

    mov.f32 %acc, 0f00000000;
    add.u32 %rounds, %cols, 127;
    shr.u32 %rounds, %rounds, 7;
    mov.u32 %i, 0;

loop:
    setp.ge.u32 %p, %i, %rounds;
    @%p bra reduce;
    mul.lo.u32 %col, %i, 128;
    add.u32 %col, %col, %tx;
    setp.lt.u32 %in, %col, %cols;

    shr.u32 %blk, %col, 5;
    and.b32 %j, %col, 31;
    mul.wide.u32 %qb, %blk, 34;
    add.u64 %qb, %w, %qb;""")
    out.append(LOAD)
    out.append("""
    mul.wide.u32 %xaddr, %col, 4;
    add.u64 %xaddr, %x, %xaddr;
    mov.f32 %xv, 0f00000000;
    @%in ld.global.f32 %xv, [%xaddr];
    @%in fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %i, %i, 1;
    bra loop;
""")
    out.append(REDUCE)
    return "\n".join(out)


def tile():
    """`q8gemv_tile`: như `gemv_tile2` (gen_rows.py) nhưng trọng số Q8_0, hàng 2176 byte."""
    row_b = 2048 // 32 * 34
    lines = [f"""
.visible .entry q8gemv_tile(
    .param .u64 pw, .param .u64 px, .param .u64 py,
    .param .u32 pxs, .param .u32 pys, .param .u32 pn
)
{{
    .reg .u64 %w, %x<4>, %y, %off, %wj;
    .reg .u32 %tx, %lane, %wid, %r, %t, %n, %last, %xs, %ys, %u, %i, %sm, %mask;
    .reg .pred %p;
    .reg .f32 %a<16>, %v<4>, %b<4>, %z, %df, %qf;
    .reg .b16 %h<4>;
    .reg .u32 %q<4>;
    .shared .align 16 .b8 partial[256];
    ld.param.u64 %w, [pw];
    ld.param.u64 %y, [py];
    ld.param.u32 %n, [pn];
    ld.param.u32 %xs, [pxs];
    ld.param.u32 %ys, [pys];
    sub.u32 %last, %n, 1;
    mov.u32 %tx, %tid.x;
    mov.u32 %mask, 0xffffffff;
    and.b32 %lane, %tx, 31;
    shr.u32 %wid, %tx, 5;
    mov.u32 %r, %ctaid.x;
    shl.b32 %r, %r, 2;
    mov.u32 %t, %ctaid.y;
    shl.b32 %t, %t, 2;
    mul.wide.u32 %off, %r, {row_b};
    add.u64 %w, %w, %off;
    mul.wide.u32 %off, %wid, 34;
    add.u64 %w, %w, %off;
    cvt.u64.u32 %off, %lane;
    add.u64 %wj, %w, %off;"""]
    emit = lines.append
    for t in range(4):
        emit(f"""    ld.param.u64 %x{t}, [px];
    add.u32 %u, %t, {t};
    min.u32 %u, %u, %last;
    mad.lo.u32 %u, %u, %xs, %tx;
    mul.wide.u32 %off, %u, 4;
    add.u64 %x{t}, %x{t}, %off;""")
    for j in range(16):
        emit(f"    mov.f32 %a{j}, 0f00000000;")
    emit("    mov.u32 %i, 0;\nLOOP:")
    for k in range(2):
        for r in range(4):
            at = row_b * r + 136 * k
            emit(f"    ld.global.b16 %h{r}, [%w+{at}];")
            emit(f"    ld.global.s8 %q{r}, [%wj+{at + 2}];")
        for t in range(4):
            emit(f"    ld.global.f32 %v{t}, [%x{t}+{512*k}];")
        for r in range(4):
            emit(f"""    cvt.f32.f16 %df, %h{r};
    cvt.rn.f32.s32 %qf, %q{r};
    mul.rn.f32 %b{r}, %df, %qf;
    cvt.rn.f16.f32 %h{r}, %b{r};
    cvt.f32.f16 %b{r}, %h{r};""")
        for j in range(16):
            emit(f"    fma.rn.f32 %a{j}, %b{j%4}, %v{j//4}, %a{j};")
    emit("    add.u64 %w, %w, 272;\n    add.u64 %wj, %wj, 272;")
    for t in range(4):
        emit(f"    add.u64 %x{t}, %x{t}, 1024;")
    emit("""    add.u32 %i, %i, 1;
    setp.lt.u32 %p, %i, 8;
    @%p bra LOOP;
    mov.u32 %sm, partial;
    mad.lo.u32 %sm, %wid, 64, %sm;
    setp.eq.u32 %p, %lane, 0;""")
    for step in (16, 8, 4, 2, 1):
        for j in range(16):
            emit(f"    shfl.sync.down.b32 %z, %a{j}, {step}, 31, %mask;")
            emit(f"    add.f32 %a{j}, %a{j}, %z;")
    for j in range(16):
        emit(f"    @%p st.shared.f32 [%sm+{4*j}], %a{j};")
    emit("""    bar.sync 0;
    setp.ge.u32 %p, %tx, 16;
    @%p bra DONE;
    shr.u32 %u, %tx, 2;
    add.u32 %t, %t, %u;
    setp.ge.u32 %p, %t, %n;
    @%p bra DONE;
    and.b32 %u, %tx, 3;
    add.u32 %r, %r, %u;
    mad.lo.u32 %u, %t, %ys, %r;
    mul.wide.u32 %off, %u, 4;
    add.u64 %y, %y, %off;
    mov.u32 %sm, partial;
    mad.lo.u32 %sm, %tx, 4, %sm;
    ld.shared.f32 %a0, [%sm];
    ld.shared.f32 %a1, [%sm+64];
    ld.shared.f32 %a2, [%sm+128];
    ld.shared.f32 %a3, [%sm+192];
    add.f32 %a0, %a0, %a1;
    add.f32 %a0, %a0, %a2;
    add.f32 %a0, %a0, %a3;
    st.global.f32 [%y], %a0;
DONE:
    ret;
}
""")
    return "\n".join(lines)


DEQ = """
// One thread per element: f16 [rows, cols] row-major, as pack_f16. Q8_0 blocks are
// contiguous, so element e lives in block e / 32 whatever its row (cols % 32 == 0).
.visible .entry q8deq(
    .param .u64 psrc, .param .u64 pdst, .param .u32 pn
)
{
    .reg .pred %p;
    .reg .b16 %h;
    .reg .f32 %df, %qf, %wv;
    .reg .u32 %e, %n, %blk, %j, %qi;
    .reg .u64 %qb, %jo, %d;
    ld.param.u32 %n, [pn];
    mov.u32 %e, %ctaid.x;
    mov.u32 %j, %ntid.x;
    mov.u32 %qi, %tid.x;
    mad.lo.u32 %e, %e, %j, %qi;
    setp.ge.u32 %p, %e, %n;
    @%p bra DONE;
    ld.param.u64 %qb, [psrc];
    ld.param.u64 %d, [pdst];
    shr.u32 %blk, %e, 5;
    and.b32 %j, %e, 31;
    mul.wide.u32 %jo, %blk, 34;
    add.u64 %qb, %qb, %jo;
    ld.global.b16 %h, [%qb];
    cvt.u64.u32 %jo, %j;
    add.u64 %jo, %qb, %jo;
    ld.global.s8 %qi, [%jo+2];
    cvt.f32.f16 %df, %h;
    cvt.rn.f32.s32 %qf, %qi;
    mul.rn.f32 %wv, %df, %qf;
    cvt.rn.f16.f32 %h, %wv;
    mul.wide.u32 %jo, %e, 2;
    add.u64 %d, %d, %jo;
    st.global.b16 [%d], %h;
DONE:
    ret;
}
"""


if __name__ == "__main__":
    Path(__file__).with_name("q8.ptx").write_text(
        "// Generated by gen_q8.py. Do not edit by hand.\n"
        + gemv(False) + "\n" + gemv(True) + tile() + DEQ,
        encoding="ascii",
        newline="\n",
    )
