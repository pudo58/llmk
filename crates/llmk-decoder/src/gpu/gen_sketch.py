"""Sinh sketch.ptx: chọn token qua bản phác 2 bit của LM head Q6_K.

- `sketch_scan`: điểm thô của mọi hàng từ bản phác. Ghi cận trên của điểm thật, và hàng thô tốt nhất
  của mỗi 256 hàng.
- `sketch_seed`: điểm thật của các hàng tốt nhất đó; khoá lớn nhất nằm trong một ô.
- `sketch_exact`: điểm thật của mọi hàng có cận trên chạm tới ô đó.

Điểm thật tính bằng đúng thân vòng của `q6gemv2` nên trùng từng bit. Chạy cạnh sketch.ptx.
"""
from pathlib import Path

from gemv2_vec import q6

# Bản phác: 32 hàng xen kẽ theo từ 32 bit. Mỗi byte giữ 4 cột: nibble thấp là dấu `a`, nibble cao là
# dấu `b`. Giá trị cột = scale * (a + LOW * b), với a, b = ±1.
LOW = "0f3f09d89e"  # 0,53846157 = LOW trong `llmk_consts::decoder::gpu::sketch`
WORDS = 128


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


if __name__ == "__main__":
    regs, body = exact_body()
    Path(__file__).with_name("sketch.ptx").write_text(
        "// Generated by gen_sketch.py. Do not edit.\n" + scan() + seed(regs, body) + exact(regs, body),
        encoding="ascii", newline="\n",
    )
