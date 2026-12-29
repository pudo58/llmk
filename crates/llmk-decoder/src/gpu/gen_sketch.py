"""Sinh sketch.ptx: chọn token qua bản phác 2 bit của LM head Q6_K.

- `sketch_scan`: điểm thô của mọi hàng từ bản phác. Ghi cận trên của điểm thật, và hàng thô tốt nhất
  của mỗi 256 hàng.
- `sketch_seed`: điểm thật của các hàng tốt nhất đó; khoá lớn nhất nằm trong một ô.
- `sketch_exact`: điểm thật của mọi hàng có cận trên chạm tới ô đó.

Lấy `k` token đứng đầu thì thay hai kernel sau bằng:

- `sketch_seeds`: điểm thật của từng hàng tốt nhất.
- `sketch_rank`: điểm hạng `k` trong số đó thành ô khoá. Nó không vượt điểm hạng `k` của mọi hàng.
- `sketch_lead`: gom mọi hàng có điểm thật từ ô đó trở lên vào danh sách.

Điểm thật tính bằng đúng thân vòng của `q6gemv2` nên trùng từng bit. Chạy cạnh sketch.ptx.

Các kernel trên đóng sẵn 2.048 cột (Qwen4). sketch_any.ptx có bản nhận số cột qua tham số cuối `pcols`, bội số
của 256: shared memory tĩnh tối đa 48 KB một khối, nên `sketch_any_scan` dựng bảng tra và chấm từng đoạn 2.048 cột.
"""
from gemv2_vec import q6
from ptx_text import write

# Bản phác: 32 hàng xen kẽ theo từ 32 bit. Mỗi byte giữ 4 cột: nibble thấp là dấu `a`, nibble cao là
# dấu `b`. Giá trị cột = scale * (a + LOW * b), với a, b = ±1.
LOW = "0f3f09d89e"  # 0,53846157 = LOW trong `llmk_consts::decoder::gpu::sketch`
WORDS = 128
LIST = 1024  # như `llmk_consts::decoder::gpu::sketch`


def scan():
    lines = ["""
// One block of 256 threads scores 256 rows. Thread = row; its words are interleaved with 31 others.
.visible .entry sketch_scan(
    .param .u64 pw, .param .u64 pmeta, .param .u64 px, .param .u64 phi, .param .u64 pbest,
    .param .u64 pcell, .param .f32 psigmas, .param .u32 pn
)
{
    .shared .align 16 .b8 lut[32768];
    .shared .align 8 .b8 top[8];
    .shared .align 4 .b8 part[32];
    .reg .pred %p, %q;
    .reg .u32 %t, %row, %n, %lane, %g, %k, %sm, %i, %w, %a, %bits, %mask;
    .reg .u64 %wp, %meta, %x, %hi, %best, %off, %key, %cell;
    .reg .f32 %square, %x<4>, %s<8>, %v<4>, %one, %two, %l, %c, %sig, %zx, %sum;
    mov.u32 %t, %tid.x;
    mov.u32 %row, %ctaid.x;
    shl.b32 %row, %row, 8;
    add.u32 %row, %row, %t;
    ld.param.u64 %x, [px];
    // lut[g][v] = sum of +-x over columns 4g..4g+3, sign from bit j of v. Each thread fills two groups.
    mov.f32 %square, 0f00000000;
    mov.u32 %k, 0;
LUT:
    shl.b32 %g, %k, 8;
    add.u32 %g, %g, %t;
    mul.wide.u32 %off, %g, 16;
    add.u64 %off, %x, %off;
    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%off];
    fma.rn.f32 %square, %x0, %x0, %square;
    fma.rn.f32 %square, %x1, %x1, %square;
    fma.rn.f32 %square, %x2, %x2, %square;
    fma.rn.f32 %square, %x3, %x3, %square;
    add.f32 %s3, %x0, %x1;
    sub.f32 %s1, %x0, %x1;
    neg.f32 %s2, %s1;
    neg.f32 %s0, %s3;
    add.f32 %s7, %x2, %x3;
    sub.f32 %s5, %x2, %x3;
    neg.f32 %s6, %s5;
    neg.f32 %s4, %s7;
    shl.b32 %g, %g, 6;
    mov.u32 %sm, lut;
    add.u32 %sm, %sm, %g;"""]
    emit = lines.append
    for h in range(4):
        for j in range(4):
            emit(f"    add.f32 %v{j}, %s{j}, %s{4 + h};")
        emit(f"    st.shared.v4.f32 [%sm+{16 * h}], {{%v0, %v1, %v2, %v3}};")
    emit("""    add.u32 %k, %k, 1;
    setp.lt.u32 %p, %k, 2;
    @%p bra LUT;
    // |x|^2: each warp adds its share, then every thread adds the eight shares.
    and.b32 %lane, %t, 31;
    shr.u32 %g, %t, 5;""")
    for step in (16, 8, 4, 2, 1):
        emit(f"""    shfl.sync.down.b32 %l, %square, {step}, 31, 0xffffffff;
    add.f32 %square, %square, %l;""")
    emit("""    setp.ne.u32 %p, %lane, 0;
    mov.u32 %sm, part;
    shl.b32 %g, %g, 2;
    add.u32 %sm, %sm, %g;
    @!%p st.shared.f32 [%sm], %square;
    setp.ne.u32 %p, %t, 0;
    mov.u64 %key, 0;
    @!%p st.shared.u64 [top], %key;
    // The first block also clears the key cell; sketch_seed only starts after this kernel.
    mov.u32 %g, %ctaid.x;
    or.b32 %g, %g, %t;
    setp.eq.u32 %q, %g, 0;
    ld.param.u64 %cell, [pcell];
    @%q st.global.u64 [%cell], %key;
    bar.sync 0;
    mov.f32 %zx, 0f00000000;""")
    for w in range(8):
        emit(f"""    ld.shared.f32 %l, [part+{4 * w}];
    add.f32 %zx, %zx, %l;""")
    emit("""    sqrt.rn.f32 %zx, %zx;
    ld.param.f32 %l, [psigmas];
    mul.f32 %zx, %zx, %l;
    ld.param.u32 %n, [pn];
    setp.ge.u32 %q, %row, %n;
    @%q bra JOIN;
    and.b32 %lane, %row, 31;
    shr.u32 %g, %row, 5;
    ld.param.u64 %wp, [pw];
    mul.wide.u32 %off, %g, 16384;
    add.u64 %wp, %wp, %off;
    mul.wide.u32 %off, %lane, 4;
    add.u64 %wp, %wp, %off;
    mov.f32 %one, 0f00000000;
    mov.f32 %two, 0f00000000;
    mov.u32 %sm, lut;
    mov.u32 %i, 0;
ROW:""")
    for u in range(4):
        emit(f"    ld.global.nc.u32 %w, [%wp+{128 * u}];")
        for b in range(8):
            shift = 4 * b - 2
            op = f"shl.b32 %a, %w, {-shift}" if shift < 0 else f"shr.u32 %a, %w, {shift}"
            acc = "%two" if b & 1 else "%one"
            emit(f"""    {op};
    and.b32 %a, %a, 60;
    add.u32 %a, %a, %sm;
    ld.shared.f32 %l, [%a+{256 * u + 64 * (b >> 1)}];
    add.f32 {acc}, {acc}, %l;""")
    emit(f"""    add.u64 %wp, %wp, 512;
    add.u32 %sm, %sm, 1024;
    add.u32 %i, %i, 4;
    setp.lt.u32 %p, %i, {WORDS};
    @%p bra ROW;
    // meta: scale and error of the row. score = scale * (one + LOW * two)
    ld.param.u64 %meta, [pmeta];
    mul.wide.u32 %off, %row, 8;
    add.u64 %meta, %meta, %off;
    ld.global.nc.v2.f32 {{%c, %sig}}, [%meta];
    fma.rn.f32 %sum, %two, {LOW}, %one;
    mul.f32 %sum, %sum, %c;
    fma.rn.f32 %l, %zx, %sig, %sum;
    ld.param.u64 %hi, [phi];
    mul.wide.u32 %off, %row, 4;
    add.u64 %hi, %hi, %off;
    st.global.f32 [%hi], %l;
    mov.b32 %bits, %sum;
    shr.s32 %mask, %bits, 31;
    or.b32 %mask, %mask, 0x80000000;
    xor.b32 %bits, %bits, %mask;
    mov.b64 %key, {{%row, %bits}};
    atom.shared.max.u64 %key, [top], %key;
JOIN:
    bar.sync 0;
    @%p ret;
    setp.ne.u32 %p, %t, 0;
    @%p ret;
    ld.shared.u32 %row, [top];
    ld.param.u64 %best, [pbest];
    mov.u32 %g, %ctaid.x;
    mul.wide.u32 %off, %g, 4;
    add.u64 %best, %best, %off;
    st.global.u32 [%best], %row;
    ret;
}}
""")
    text = "\n".join(lines)
    # Sau vòng ROW `%p` là false ở mọi luồng, nên lối ra sớm ở JOIN không cần.
    return text.replace("    @%p ret;\n    setp.ne.u32 %p, %t, 0;", "    setp.ne.u32 %p, %t, 0;")


def scan_any():
    """`sketch_scan` cho số cột bất kỳ: vòng SEG gồm dựng bảng tra, chờ, rồi cộng phần của mỗi hàng."""
    text = scan()

    def cut(start, end):
        a = text.index(start)
        return text[a:text.index(end, a)]

    fill_from = "    mov.f32 %square, 0f00000000;\n"
    square_from = "    // |x|^2: each warp"
    rows_from = "    ld.param.u32 %n, [pn];\n"
    loop_from = "    mov.u32 %sm, lut;\n    mov.u32 %i, 0;\nROW:"
    tail_from = "    // meta: scale and error"
    head = text[:text.index(fill_from)]
    fill = cut(fill_from, square_from)
    square = cut(square_from, rows_from)
    setup = cut(rows_from, loop_from)
    loop = cut(loop_from, tail_from)
    tail = text[text.index(tail_from):]
    for old, new in [
        ("sketch_scan(", "sketch_any_scan("),
        (".param .u32 pn\n)", ".param .u32 pn, .param .u32 pcols\n)"),
        (".reg .pred %p, %q;", ".reg .pred %p, %q, %in;\n    .reg .u32 %cols, %seg, %left, %words;"),
    ]:
        assert old in head
        head = head.replace(old, new)
    # Cột ngoài `cols` tính là 0.
    load = "    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%off];\n"
    column = "    mul.wide.u32 %off, %g, 16;\n"
    assert load in fill and column in fill
    fill = fill.replace(fill_from, "").replace(column, """    shl.b32 %i, %seg, 9;
    add.u32 %i, %i, %g;
    shl.b32 %a, %i, 2;
    setp.lt.u32 %in, %a, %cols;
    mul.wide.u32 %off, %i, 16;
""").replace(load, "".join(f"    mov.f32 %x{i}, 0f00000000;\n" for i in range(4)) + load.replace("    ld", "    @%in ld"))
    # Bước cộng |x|^2 cũng xoá hai ô khoá; ô trong khối phải xoá trước lần ghi đầu tiên, nên vẫn đứng trước JOIN.
    stride = "    mul.wide.u32 %off, %g, 16384;\n"
    skip = "    @%q bra JOIN;\n"
    assert stride in setup and skip in setup
    setup = setup.replace(stride, "    shl.b32 %a, %cols, 3;\n    mul.wide.u32 %off, %g, %a;\n").replace(skip, "")
    loop = loop.replace(f"%i, {WORDS};", "%i, %words;")
    return "".join([
        head, fill_from, "    ld.param.u32 %cols, [pcols];\n", setup, "    mov.u32 %seg, 0;\nSEG:\n", fill, f"""    bar.sync 0;
    // Words of this segment.
    shr.u32 %left, %cols, 4;
    shl.b32 %i, %seg, 7;
    sub.u32 %left, %left, %i;
    min.u32 %words, %left, {WORDS};
    @%q bra SEGEND;
""", loop, f"""SEGEND:
    bar.sync 0;
    add.u32 %seg, %seg, 1;
    setp.gt.u32 %p, %left, {WORDS};
    @%p bra SEG;
""", square, "    ld.param.u32 %n, [pn];\n    setp.ge.u32 %q, %row, %n;\n    @%q bra JOIN;\n", tail])


def exact_body():
    """Thân vòng của `q6gemv2` với `split = 1`: `%acc` là điểm của hàng ở `%rowbase`."""
    text = q6("SK", False)
    start = text.index("    shr.u32 %u0, %lane, 4;\n    and.b32 %t, %lane, 15;")
    end = text.index("    setp.eq.u32 %plane0, %lane, 0;")
    regs = [line for line in text.splitlines() if line.startswith("    .reg")]
    return "\n".join(regs), text[start:end]


KEY = """    // Ordered float bits in the high word, row in the low word: ties go to the larger row, both
    // zeros are equal, NaN wins and forces the host fallback (same key as greedy_tile).
    setp.nan.f32 %nan, %acc, %acc;
    setp.eq.f32 %zero, %acc, 0f00000000;
    mov.b32 %u0, %acc;
    @%zero mov.u32 %u0, 0;
    shr.s32 %u1, %u0, 31;
    or.b32 %u1, %u1, 0x80000000;
    xor.b32 %u0, %u0, %u1;
    @%nan mov.u32 %u0, 0xffffffff;
    mov.b64 %key, {%row, %u0};
    setp.eq.u32 %p0, %lane, 0;
    @%p0 atom.global.max.u64 %key, [%cell], %key;
"""

HEAD = """    ld.param.u64 %w, [pw];
    ld.param.u64 %x, [px];
    ld.param.u64 %cell, [pcell];
    ld.param.u32 %rows, [pn];
    mov.u32 %tix, %tid.x;
    shr.u32 %warp, %tix, 5;
    and.b32 %lane, %tix, 31;
    mov.u32 %split, 1;
    mov.u32 %part, 0;
    mov.u32 %nblocks, 8;
    mov.u32 %u0, 0;
    setp.eq.u32 %pvalid, %u0, 0;
    mov.u32 %u0, %ctaid.x;
    shl.b32 %u0, %u0, 3;
    add.u32 %grp, %u0, %warp;
"""

ROW = """    mul.wide.u32 %addr, %row, 1680;
    add.u64 %rowbase, %w, %addr;
    mov.f32 %acc, 0f00000000;
"""


def seed(regs, body):
    return f"""
// One warp per entry of `best`: the exact score of that row goes into the cell.
.visible .entry sketch_seed(
    .param .u64 pw, .param .u64 px, .param .u64 pbest, .param .u64 pcell, .param .u32 pn
)
{{
{regs}
    .reg .u64 %cell, %key;
    .reg .u32 %grp;
    .reg .pred %nan, %zero;
{HEAD}    setp.ge.u32 %p0, %grp, %rows;
    @%p0 ret;
    ld.param.u64 %addr, [pbest];
    mul.wide.u32 %r64, %grp, 4;
    add.u64 %addr, %addr, %r64;
    ld.global.u32 %row, [%addr];
{ROW}{body.replace("SK", "SEED")}{KEY}    ret;
}}
"""


def seeds(regs, body):
    return f"""
// One warp per entry of `best`: the exact score of that row goes into scores[entry].
.visible .entry sketch_seeds(
    .param .u64 pw, .param .u64 px, .param .u64 pbest, .param .u64 pcell, .param .u32 pn
)
{{
{regs}
    .reg .u64 %cell;
    .reg .u32 %grp;
{HEAD}    setp.ge.u32 %p0, %grp, %rows;
    @%p0 ret;
    ld.param.u64 %addr, [pbest];
    mul.wide.u32 %r64, %grp, 4;
    add.u64 %addr, %addr, %r64;
    add.u64 %cell, %cell, %r64;
    ld.global.u32 %row, [%addr];
{ROW}{body.replace("SK", "SEEDS")}    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.f32 [%cell], %acc;
    ret;
}}
"""


RANK = """
// One thread per score: the one with exactly k - 1 scores ahead of it writes the key cell, which
// sketch_scan cleared. No such score leaves the cell at 0: sketch_lead then keeps every row.
.visible .entry sketch_rank(
    .param .u64 pscore, .param .u64 pcell, .param .u64 plist, .param .u32 pn, .param .u32 pk
)
{
    .reg .pred %p, %q;
    .reg .u32 %t, %n, %k, %i, %count, %b, %mask;
    .reg .u64 %s, %at, %off, %key;
    .reg .f32 %mine, %other;
    mov.u32 %t, %ctaid.x;
    shl.b32 %t, %t, 8;
    mov.u32 %i, %tid.x;
    add.u32 %t, %t, %i;
    // The first thread also clears the list counter.
    setp.eq.u32 %p, %t, 0;
    ld.param.u64 %at, [plist];
    mov.u64 %key, 0;
    @%p st.global.u64 [%at], %key;
    ld.param.u32 %n, [pn];
    setp.ge.u32 %p, %t, %n;
    @%p ret;
    ld.param.u64 %s, [pscore];
    mul.wide.u32 %off, %t, 4;
    add.u64 %at, %s, %off;
    ld.global.f32 %mine, [%at];
    mov.u32 %count, 0;
    mov.u32 %i, 0;
NEXT:
    ld.global.f32 %other, [%s];
    setp.gt.f32 %p, %other, %mine;
    setp.eq.f32 %q, %other, %mine;
    setp.lt.and.u32 %q, %i, %t, %q;
    or.pred %p, %p, %q;
    selp.u32 %b, 1, 0, %p;
    add.u32 %count, %count, %b;
    add.u64 %s, %s, 4;
    add.u32 %i, %i, 1;
    setp.lt.u32 %p, %i, %n;
    @%p bra NEXT;
    ld.param.u32 %k, [pk];
    sub.u32 %k, %k, 1;
    setp.ne.u32 %p, %count, %k;
    @%p ret;
    setp.nan.f32 %p, %mine, %mine;
    @%p ret;
    mov.b32 %b, %mine;
    shr.s32 %mask, %b, 31;
    or.b32 %mask, %mask, 0x80000000;
    xor.b32 %b, %b, %mask;
    mov.b64 %key, {%t, %b};
    ld.param.u64 %at, [pcell];
    st.global.u64 [%at], %key;
    ret;
}
"""

# Lệnh có điều kiện thay cho rẽ nhánh: cả warp phải tới `shfl` của hàng kế cùng lúc.
APPEND = f"""    setp.eq.u32 %p0, %lane, 0;
    setp.geu.f32 %keep, %acc, %floor;
    and.pred %p0, %p0, %keep;
    ld.param.u64 %addr, [plist];
    @%p0 atom.global.add.u32 %u0, [%addr], 1;
    setp.lt.and.u32 %p0, %u0, {LIST}, %p0;
    mul.wide.u32 %r64, %u0, 8;
    add.u64 %addr, %addr, %r64;
    @%p0 st.global.f32 [%addr+16], %acc;
    @%p0 st.global.u32 [%addr+20], %row;
"""


def lead(regs, body):
    """`sketch_exact`, nhưng hàng đạt sàn được ghi vào danh sách thay vì tranh ô khoá."""
    text = exact(regs, body)
    for old, new in [
        (KEY, APPEND),
        ("sketch_exact(", "sketch_lead("),
        (".param .u64 pcell, .param .u32 pn", ".param .u64 pcell, .param .u64 plist, .param .u32 pn"),
        ("the best exact score is scored exactly.", "the key cell is scored exactly, then listed."),
    ]:
        assert old in text
        text = text.replace(old, new)
    return text


def exact(regs, body):
    return f"""
// One warp per 32 rows: every row whose upper bound reaches the best exact score is scored exactly.
// The comparison is unordered, so a NaN bound keeps its row.
.visible .entry sketch_exact(
    .param .u64 pw, .param .u64 px, .param .u64 phi, .param .u64 pcell, .param .u32 pn
)
{{
{regs}
    .reg .u64 %cell, %key;
    .reg .u32 %grp, %live, %first, %low;
    .reg .f32 %hi, %floor;
    .reg .pred %nan, %zero, %keep, %in;
{HEAD}    shl.b32 %first, %grp, 5;
    add.u32 %row, %first, %lane;
    setp.lt.u32 %in, %row, %rows;
    mov.f32 %hi, 0f00000000;
    ld.param.u64 %addr, [phi];
    mul.wide.u32 %r64, %row, 4;
    add.u64 %addr, %addr, %r64;
    @%in ld.global.f32 %hi, [%addr];
    // Undo the ordered-bits map of the key.
    ld.global.u32 %u0, [%cell+4];
    shr.s32 %u1, %u0, 31;
    not.b32 %u1, %u1;
    or.b32 %u1, %u1, 0x80000000;
    xor.b32 %u0, %u0, %u1;
    mov.b32 %floor, %u0;
    setp.geu.f32 %keep, %hi, %floor;
    and.pred %keep, %keep, %in;
    vote.sync.ballot.b32 %live, %keep, 0xffffffff;
NEXT:
    setp.eq.u32 %p0, %live, 0;
    @%p0 ret;
    brev.b32 %low, %live;
    clz.b32 %low, %low;
    add.u32 %row, %first, %low;
    sub.u32 %u0, %live, 1;
    and.b32 %live, %live, %u0;
{ROW}{body.replace("SK", "EX")}{KEY}    bra NEXT;
}}
"""


def any_cols(text):
    """Kernel chấm thật cho số cột bất kỳ."""
    head = "    mov.u32 %nblocks, 8;\n"
    assert text.count("1680") == 1 and head in text and text.count(".param .u32 pn\n)") == 1
    text = text.replace(head, "    ld.param.u32 %nblocks, [pcols];\n    shr.u32 %nblocks, %nblocks, 8;\n"
                              "    mul.lo.u32 %step, %nblocks, 210;\n    cvt.u64.u32 %stride, %step;\n")
    text = text.replace("    mul.wide.u32 %addr, %row, 1680;\n",
                        "    cvt.u64.u32 %addr, %row;\n    mul.lo.u64 %addr, %addr, %stride;\n")
    text = text.replace(".param .u32 pn\n)", ".param .u32 pn, .param .u32 pcols\n)")
    return text.replace(".entry sketch_", ".entry sketch_any_")


if __name__ == "__main__":
    regs, body = exact_body()
    note = "// Generated by gen_sketch.py. Do not edit.\n"
    exacts = [seed(regs, body), exact(regs, body), seeds(regs, body), lead(regs, body)]
    write("sketch.ptx", note + scan() + "".join(exacts[:3]) + RANK + exacts[3])
    write("sketch_any.ptx", note + scan_any() + "".join(map(any_cols, exacts)))
