"""Sinh attn_wide.ptx: attention nhìn cả prefix cho lô nhiều token, head 128 (`wide_part`) và 64 (`wide64_part`).

Cùng phép tính với `span_part` rồi `span_merge` của `gen_attn_full.py`. Khác ở cách chia việc: một khối 4 warp
giữ 128 hàng q cùng nhóm K/V (hàng `r` là token con `r // G`, head `r % G`; hàng thừa để 0 và không ghi ra).
Cả khối đọc chung từng đoạn 32 vị trí K, V vào bộ nhớ chia sẻ, nên mỗi giá trị K/V chỉ đọc từ card một lần cho
128 hàng. Mỗi warp đi hết prefix cho 32 hàng của nó, nên không còn bước gộp.

Bộ nhớ chia sẻ xếp theo ô 16 x 16 giá trị liền nhau (512 byte), đúng phần một lệnh `ldmatrix.x4` đọc: đọc theo
cả hàng thì mọi luồng trúng cùng một ngăn nhớ và phải xếp hàng.

Trong lúc tính đoạn này, lệnh đọc đoạn kế đã chạy (`%n`). Thứ tự đoạn từ mới về cũ như `span_part`.
"""

from gen_attn_full import FAR, LOG2E, SCALE, before
from ptx_text import write

ROWS, WARPS, STEP = 128, 4, 32
CELL = 512  # byte một ô 16 hàng x 16 giá trị


class Size:
    """Cỡ các vùng của kernel cho một độ rộng head."""

    def __init__(self, name, head):
        self.name, self.head = name, head
        self.row = head * 2  # một hàng q, K hay V dạng FP16
        self.band = 16 * self.row  # 16 hàng
        self.sk = ROWS * self.row
        self.sv = self.sk + STEP * self.row
        self.smem = self.sv + STEP * self.row
        self.quads = STEP * self.row // (ROWS * 16)  # lệnh đọc 16 byte mỗi luồng cho một đoạn K
        self.each = ROWS * 16 // self.row  # hàng K mà mọi luồng cùng đọc trong một lệnh
        self.log = head.bit_length() - 1


def header(z):
    return f"""
.visible .entry {z.name}(
    .param .u64 pq, .param .u64 pk, .param .u64 pv, .param .u64 pout,
    .param .u32 pbase, .param .u32 pcount, .param .u32 pnq, .param .u32 pnkv,
    .param .u64 psinks, .param .u32 pwindow
)
{{
    .shared .align 16 .b8 fw_s[{z.smem}];
    .reg .pred %p, %any, %grow, %masked, %ok<4>;
    .reg .f32 %acc<128>, %c<32>, %m<4>, %nm<4>, %sum<4>, %x, %y, %r<4>, %f<4>;
    .reg .b32 %a<4>, %b<4>, %w<16>, %n<{8 * z.quads}>, %h0, %h1;
    .reg .u32 %tx, %lane, %warp, %g, %col, %grp, %tile, %count, %base, %nq, %nkv, %group, %per, %qrow, %kvrow;
    .reg .u32 %row<4>, %len<4>, %least, %last, %unit, %at, %u, %i, %nrow, %ncol, %window, %from<4>, %late;
    .reg .s32 %go, %floor;
    .reg .u64 %q, %kb, %vb, %out, %off, %sm, %sa, %sk, %sv, %sq, %ss, %dst, %pa;
    mov.u32 %tx, %tid.x;
    and.b32 %lane, %tx, 31;
    shr.u32 %warp, %tx, 5;
    shr.u32 %g, %lane, 2;
    and.b32 %col, %lane, 3;
    shl.b32 %col, %col, 1;
    ld.param.u32 %window, [pwindow];
    ld.param.u32 %nq, [pnq];
    ld.param.u32 %nkv, [pnkv];
    ld.param.u32 %count, [pcount];
    ld.param.u32 %base, [pbase];
    div.u32 %group, %nq, %nkv;
    mov.u32 %per, {ROWS};
    div.u32 %per, %per, %group;
    shl.b32 %qrow, %nq, {z.log + 2};
    shl.b32 %kvrow, %nkv, {z.log + 1};
    mov.u32 %grp, %ctaid.x;
    mov.u32 %tile, %ctaid.y;
    mul.lo.u32 %tile, %tile, %per;
    mov.u64 %sm, fw_s;
"""


def fetch(emit, z, unit):
    """Đọc đoạn `unit` của K rồi V vào `%n`. Vị trí quá cuối thì đọc lại vị trí cuối, điểm của nó bị che."""
    emit(f"shl.b32 %i, {unit}, 5;")
    emit("add.u32 %i, %i, %nrow;")
    for q in range(z.quads):
        emit(f"add.u32 %u, %i, {z.each * q};")
        emit("min.u32 %u, %u, %last;")
        emit("mul.wide.u32 %off, %u, %kvrow;")
        for part, base in enumerate(("%kb", "%vb")):
            regs = ", ".join(f"%n{4 * (z.quads * part + q) + i}" for i in range(4))
            emit(f"add.u64 %pa, {base}, %off;")
            emit(f"ld.global.v4.b32 {{{regs}}}, [%pa];")


def score_at(slot, b, j):
    """Thanh ghi điểm của hàng thứ `slot` của luồng ở vị trí `at + 8 b + col + j`."""
    return 16 * (slot // 2) + 4 * b + 2 * (slot % 2) + j


def queries(emit, z):
    """Q nhân sẵn 1/sqrt(head), đổi FP16, vào `[128][head]` của bộ nhớ chia sẻ."""
    emit("ld.param.u64 %q, [pq];")
    emit("mul.lo.u32 %u, %grp, %group;")
    emit(f"mul.wide.u32 %off, %u, {z.head * 4};")
    emit("add.u64 %q, %q, %off;")
    emit("mul.wide.u32 %off, %lane, 16;")
    emit("add.u64 %q, %q, %off;")
    emit("shr.u32 %u, %lane, 2;")
    emit(f"mul.wide.u32 %sq, %u, {CELL};")
    emit("and.b32 %u, %lane, 3;")
    emit("mul.wide.u32 %off, %u, 8;")
    emit("add.u64 %sq, %sq, %off;")
    emit("add.u64 %sq, %sq, %sm;")
    emit("mov.u32 %row0, %warp;")
    if z.head < 128:
        # Một hàng chỉ đủ việc cho `head / 4` luồng đầu của warp.
        emit(f"setp.ge.u32 %p, %lane, {z.head // 4};")
        emit("@%p bra FW_QEND;")
    emit("FW_Q:")
    emit("mov.b32 %h0, 0;")
    emit("mov.b32 %h1, 0;")
    emit("div.u32 %i, %row0, %group;")
    emit("rem.u32 %u, %row0, %group;")
    emit("add.u32 %at, %tile, %i;")
    emit("setp.ge.u32 %p, %i, %per;")
    emit("setp.ge.or.u32 %p, %at, %count, %p;")
    emit("@%p bra FW_QZ;")
    emit("mul.wide.u32 %off, %at, %qrow;")
    emit("add.u64 %pa, %q, %off;")
    emit(f"mul.wide.u32 %off, %u, {z.head * 4};")
    emit("add.u64 %pa, %pa, %off;")
    emit("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%pa];")
    for i in range(4):
        emit(f"mul.f32 %f{i}, %f{i}, {SCALE[z.head]};")
    emit("cvt.rn.f16x2.f32 %h0, %f1, %f0;")
    emit("cvt.rn.f16x2.f32 %h1, %f3, %f2;")
    emit("FW_QZ:")
    emit("shr.u32 %u, %row0, 4;")
    emit(f"mul.wide.u32 %off, %u, {z.band};")
    emit("add.u64 %pa, %sq, %off;")
    emit("and.b32 %u, %row0, 15;")
    emit("mul.wide.u32 %off, %u, 32;")
    emit("add.u64 %pa, %pa, %off;")
    emit("st.shared.v2.b32 [%pa], {%h0, %h1};")
    emit(f"add.u32 %row0, %row0, {WARPS};")
    emit(f"setp.lt.u32 %p, %row0, {ROWS};")
    emit("@%p bra FW_Q;")
    if z.head < 128:
        emit("FW_QEND:")


def rows(emit, z):
    """Bốn hàng của luồng (`8 slot + g` trong warp): có token thật không, và nhìn tới vị trí nào."""
    for slot in range(4):
        emit(f"mad.lo.u32 %u, %warp, 32, {8 * slot};")
        emit(f"add.u32 %row{slot}, %u, %g;")
        emit(f"div.u32 %i, %row{slot}, %group;")
        emit("add.u32 %u, %tile, %i;")
        emit(f"setp.lt.u32 %ok{slot}, %i, %per;")
        emit(f"setp.lt.and.u32 %ok{slot}, %u, %count, %ok{slot};")
        emit("add.u32 %u, %u, %base;")
        emit("add.u32 %u, %u, 1;")
        emit(f"selp.u32 %len{slot}, %u, 0, %ok{slot};")
        before(emit, f"%from{slot}", f"%len{slot}")
    # Cả khối: vị trí mà mọi hàng đều nhìn được, và vị trí cuối của token cuối.
    emit("add.u32 %u, %tile, %per;")
    emit("setp.gt.u32 %p, %u, %count;")
    emit("min.u32 %u, %u, %count;")
    emit("add.u32 %last, %base, %u;")
    emit("sub.u32 %last, %last, 1;")
    emit("add.u32 %u, %base, %tile;")
    emit("add.u32 %u, %u, 1;")
    emit("selp.u32 %least, 0, %u, %p;")
    # Đoạn cũ nhất mà token đầu khối còn nhìn, và vị trí đầu cửa sổ của token cuối.
    before(emit, "%i", "%u")
    emit("shr.u32 %i, %i, 5;")
    emit("mov.b32 %floor, %i;")
    emit("add.u32 %u, %last, 1;")
    before(emit, "%late", "%u")


def pointers(emit, z):
    """Địa chỉ của luồng cho các lệnh `ldmatrix` và `fetch`."""
    # 16 hàng x 16 giá trị: Q (thường) và V (`.trans`) cùng khuôn địa chỉ.
    emit("and.b32 %u, %lane, 15;")
    emit("mul.wide.u32 %off, %u, 32;")
    emit("shr.u32 %u, %lane, 4;")
    emit("mul.wide.u32 %ss, %u, 16;")
    emit("add.u64 %off, %off, %ss;")
    emit(f"add.u64 %sv, %sm, {z.sv};")
    emit("add.u64 %sv, %sv, %off;")
    emit(f"mul.wide.u32 %sa, %warp, {32 * z.row};")
    emit("add.u64 %sa, %sa, %sm;")
    emit("add.u64 %sa, %sa, %off;")
    # K: ma trận 0, 1 là 8 vị trí đầu, hai nửa của 16 chiều; 2, 3 là 8 vị trí sau.
    emit("shr.u32 %u, %lane, 4;")
    emit("shl.b32 %u, %u, 3;")
    emit("and.b32 %i, %lane, 7;")
    emit("add.u32 %u, %u, %i;")
    emit("mul.wide.u32 %off, %u, 32;")
    emit(f"add.u64 %sk, %sm, {z.sk};")
    emit("add.u64 %sk, %sk, %off;")
    emit("and.b32 %u, %lane, 8;")
    emit("mul.wide.u32 %off, %u, 2;")
    emit("add.u64 %sk, %sk, %off;")
    # `fetch`: một hàng là `head / 8` lần 16 byte. Luồng `tx` giữ lần thứ `tx % (head / 8)` của hàng `tx // (head / 8)`.
    emit(f"shr.u32 %nrow, %tx, {z.log - 3};")
    emit(f"and.b32 %ncol, %tx, {z.head // 8 - 1};")
    emit("ld.param.u64 %kb, [pk];")
    emit("ld.param.u64 %vb, [pv];")
    emit(f"mul.wide.u32 %off, %grp, {z.row};")
    emit("add.u64 %kb, %kb, %off;")
    emit("add.u64 %vb, %vb, %off;")
    emit("mul.wide.u32 %off, %ncol, 16;")
    emit("add.u64 %kb, %kb, %off;")
    emit("add.u64 %vb, %vb, %off;")
    emit("mul.wide.u32 %off, %nrow, 32;")
    emit("add.u64 %dst, %sm, %off;")
    emit("shr.u32 %u, %ncol, 1;")
    emit(f"mul.wide.u32 %off, %u, {CELL};")
    emit("add.u64 %dst, %dst, %off;")
    emit("and.b32 %u, %ncol, 1;")
    emit("mul.wide.u32 %off, %u, 16;")
    emit("add.u64 %dst, %dst, %off;")


def scores(emit, z):
    """`%c` = Q K^T của đoạn, che vị trí sau token của hàng."""
    for i in range(32):
        emit(f"mov.f32 %c{i}, 0f00000000;")
    for k in range(z.head // 16):
        for s in range(2):
            emit(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0,%a1,%a2,%a3}}, [%sa+{s * z.band + k * CELL}];")
            for half in range(2):
                if s == 0:
                    regs = ",".join(f"%w{4 * half + i}" for i in range(4))
                    emit(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{regs}}}, [%sk+{half * z.band + k * CELL}];")
                for b in range(2):
                    v = ",".join(f"%c{16 * s + 4 * (2 * half + b) + i}" for i in range(4))
                    w = 4 * half + 2 * b
                    emit("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         f"{{{v}}}, {{%a0,%a1,%a2,%a3}}, {{%w{w},%w{w + 1}}}, {{{v}}};")
    emit(f"add.u32 %u, %at, {STEP};")
    emit("setp.gt.u32 %masked, %u, %least;")
    emit("setp.lt.or.u32 %masked, %at, %late, %masked;")
    emit("@!%masked bra FW_SEEN;")
    for b in range(4):
        for j in range(2):
            emit(f"add.u32 %u, %at, {8 * b + j};")
            emit("add.u32 %u, %u, %col;")
            for slot in range(4):
                i = score_at(slot, b, j)
                emit(f"setp.ge.u32 %p, %u, %len{slot};")
                emit(f"setp.lt.or.u32 %p, %u, %from{slot}, %p;")
                emit(f"selp.f32 %c{i}, {FAR}, %c{i}, %p;")
    emit("FW_SEEN:")


def weigh(emit, z):
    """`%c` thành `exp(điểm - m)`; điểm lớn hơn `m` thì nhân lại phần đã cộng."""
    emit("setp.ne.u32 %grow, 0, 0;")
    for slot in range(4):
        at = [score_at(slot, b, j) for b in range(4) for j in range(2)]
        emit(f"max.f32 %x, %c{at[0]}, %c{at[1]};")
        for i in at[2:]:
            emit(f"max.f32 %x, %x, %c{i};")
        for step in (2, 1):
            emit(f"shfl.sync.bfly.b32 %y, %x, {step}, 31, 0xffffffff;")
            emit("max.f32 %x, %x, %y;")
        emit(f"max.f32 %nm{slot}, %m{slot}, %x;")
        emit(f"setp.gt.or.f32 %grow, %nm{slot}, %m{slot}, %grow;")
    emit("vote.sync.any.pred %any, %grow, 0xffffffff;")
    emit("@!%any bra FW_KEEP;")
    for slot in range(4):
        emit(f"sub.f32 %x, %m{slot}, %nm{slot};")
        emit(f"mul.f32 %x, %x, {LOG2E};")
        emit(f"ex2.approx.ftz.f32 %r{slot}, %x;")
        emit(f"mul.f32 %sum{slot}, %sum{slot}, %r{slot};")
        emit(f"mov.f32 %m{slot}, %nm{slot};")
        for j in range(z.head // 8):
            for i in range(2):
                v = 64 * (slot // 2) + 4 * j + 2 * (slot % 2) + i
                emit(f"mul.f32 %acc{v}, %acc{v}, %r{slot};")
    emit("FW_KEEP:")
    for slot in range(4):
        for i in (score_at(slot, b, j) for b in range(4) for j in range(2)):
            emit(f"sub.f32 %x, %c{i}, %m{slot};")
            emit(f"mul.f32 %x, %x, {LOG2E};")
            emit(f"ex2.approx.ftz.f32 %c{i}, %x;")
            emit(f"add.f32 %sum{slot}, %sum{slot}, %c{i};")


def values(emit, z):
    """`%acc += P V` của đoạn."""
    for s in range(2):
        for half in range(2):
            for frag in range(4):
                lo = 16 * s + 4 * (2 * half + frag // 2) + 2 * (frag % 2)
                emit(f"cvt.rn.f16x2.f32 %w{8 * s + 4 * half + frag}, %c{lo + 1}, %c{lo};")
    for j in range(z.head // 16):
        for half in range(2):
            emit("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 f"{{%b0,%b1,%b2,%b3}}, [%sv+{half * z.band + j * CELL}];")
            for s in range(2):
                a = ",".join(f"%w{8 * s + 4 * half + i}" for i in range(4))
                for d in range(2):
                    v = ",".join(f"%acc{64 * s + 4 * (2 * j + d) + i}" for i in range(4))
                    emit("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         f"{{{v}}}, {{{a}}}, {{%b{2 * d},%b{2 * d + 1}}}, {{{v}}};")


def store(emit, z):
    emit("ld.param.u64 %out, [pout];")
    for slot in range(4):
        for step in (2, 1):
            emit(f"shfl.sync.bfly.b32 %x, %sum{slot}, {step}, 31, 0xffffffff;")
            emit(f"add.f32 %sum{slot}, %sum{slot}, %x;")
        emit(f"@!%ok{slot} bra FW_ST{slot};")
        emit(f"div.u32 %i, %row{slot}, %group;")
        emit(f"rem.u32 %u, %row{slot}, %group;")
        emit("mad.lo.u32 %u, %grp, %group, %u;")
        # Sink: thêm một điểm của head này vào tổng, giá trị của nó là 0.
        emit("ld.param.u64 %pa, [psinks];")
        emit("setp.eq.u64 %p, %pa, 0;")
        emit(f"@%p bra FW_DIV{slot};")
        emit("mul.wide.u32 %off, %u, 4;")
        emit("add.u64 %pa, %pa, %off;")
        emit("ld.global.f32 %x, [%pa];")
        emit(f"sub.f32 %x, %x, %m{slot};")
        emit(f"mul.f32 %x, %x, {LOG2E};")
        emit("ex2.approx.ftz.f32 %x, %x;")
        emit(f"add.f32 %sum{slot}, %sum{slot}, %x;")
        emit(f"FW_DIV{slot}:")
        emit(f"div.rn.f32 %x, 0f3f800000, %sum{slot};")
        emit("add.u32 %i, %i, %tile;")
        emit("mad.lo.u32 %u, %i, %nq, %u;")
        emit(f"mul.wide.u32 %off, %u, {z.head * 4};")
        emit("add.u64 %pa, %out, %off;")
        emit("mul.wide.u32 %off, %col, 4;")
        emit("add.u64 %pa, %pa, %off;")
        for j in range(z.head // 8):
            v = 64 * (slot // 2) + 4 * j + 2 * (slot % 2)
            emit(f"mul.f32 %acc{v}, %acc{v}, %x;")
            emit(f"mul.f32 %acc{v + 1}, %acc{v + 1}, %x;")
            emit(f"st.global.v2.f32 [%pa+{j * 32}], {{%acc{v}, %acc{v + 1}}};")
        emit(f"FW_ST{slot}:")
    emit("ret;")


def body(z):
    lines = []

    def emit(text):
        lines.append(text if text.endswith(":") else "    " + text)

    queries(emit, z)
    rows(emit, z)
    pointers(emit, z)
    for i in range(128):
        emit(f"mov.f32 %acc{i}, 0f00000000;")
    for slot in range(4):
        emit(f"mov.f32 %m{slot}, {FAR};")
        emit(f"mov.f32 %sum{slot}, 0f00000000;")
    emit("shr.u32 %unit, %last, 5;")
    fetch(emit, z, "%unit")
    emit("FW_LOOP:")
    # Đợi mọi warp dùng xong đoạn trước, rồi thay cả K và V.
    emit("bar.sync 0;")
    for q in range(2 * z.quads):
        regs = ", ".join(f"%n{4 * q + i}" for i in range(4))
        emit(f"st.shared.v4.b32 [%dst+{z.sk + q * z.each // 16 * z.band + q * z.each % 16 * 32}], {{{regs}}};")
    emit("mov.b32 %go, %unit;")
    emit("setp.le.s32 %p, %go, %floor;")
    emit("@%p bra FW_LAST;")
    emit("sub.u32 %at, %unit, 1;")
    fetch(emit, z, "%at")
    emit("FW_LAST:")
    emit("bar.sync 0;")
    emit("shl.b32 %at, %unit, 5;")
    scores(emit, z)
    weigh(emit, z)
    values(emit, z)
    emit("sub.s32 %go, %unit, 1;")
    emit("mov.b32 %unit, %go;")
    emit("setp.ge.s32 %p, %go, %floor;")
    emit("@%p bra FW_LOOP;")
    store(emit, z)
    return "\n".join(lines) + "\n}\n"


def main():
    sizes = [Size("wide_part", 128), Size("wide64_part", 64)]
    write("attn_wide.ptx", "// Generated by gen_attn_wide.py. Do not edit by hand.\n" + "".join(header(z) + body(z) for z in sizes))


if __name__ == "__main__":
    main()
