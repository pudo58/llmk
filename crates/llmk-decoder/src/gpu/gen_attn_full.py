"""Sinh attn_full.ptx: attention nhìn cả prefix cho head 128 và 64.

Mỗi kernel có ba bản cùng khuôn: `full_*` đóng sẵn 32 head Q và 4 head K/V (`qwen3moe`), `span_*` nhận
số head qua tham số (`qwen3`, `qwen2`, `llama`), tối đa 8 head Q mỗi nhóm, `span64_*` như vậy cho head 64. Nhóm `G` head thì mỗi 8 hàng q là `8 // G`
token: hàng `g` là token con `g // G`, head `g % G`; hàng thừa để 0 và không ghi ra.

- `full_prep`: RMSNorm (hoặc cộng bias) và RoPE cho q, k; ghi K/V mới vào cache dạng FP16, đúng dạng mà phép nhân đọc.
- `full_part`: một khối 8 warp giữ 4 token x 8 head cùng nhóm K/V, tức 32 hàng q. Mỗi warp đi qua các đoạn 16
  vị trí của riêng nó: điểm = Q K^T, softmax cộng dồn, rồi cộng P V. Hai phép nhân chạy Tensor Core, đầu
  vào FP16, cộng FP32. Hàng của mảnh điểm trùng hàng của mảnh P, nên không phải chuyển dữ liệu giữa hai phép.
- `full_merge`: gộp kết quả của mọi warp, chia tổng.

Softmax cộng dồn: giữ `m` là điểm lớn nhất đã thấy; gặp điểm lớn hơn thì nhân lại tổng và phần đã cộng với
`exp(m cũ - m mới)`. Đi từ vị trí mới về cũ vì điểm lớn hay nằm gần, để ít phải nhân lại.

`span_*` còn nhận cửa sổ (mỗi hàng chỉ nhìn chừng đó vị trí cuối; đoạn nằm ngoài cửa sổ của mọi hàng thì bỏ qua)
và "sink" của `gpt-oss`: mỗi head thêm một điểm có giá trị 0, cộng vào tổng ở bước gộp.
"""

from ptx_text import fill, write

HEAD = 128  # của `full_*` và `span_*`
NQ, NKV = 32, 4
TILE = 4
GROUP = NQ // NKV
RAW = (NQ + 2 * NKV) * HEAD * 4
KV_ROW = NKV * HEAD * 2  # K/V trên card là FP16
Q_ROW = NQ * HEAD * 4
# Hằng của `full_*`, hoặc tên thanh ghi giữ giá trị đó ở `span_*`.
FIXED = dict(head=HEAD, nq=str(NQ), kvrow=str(KV_ROW), qrow=str(Q_ROW), group=str(GROUP), grow=str(GROUP * HEAD * 4))
SPAN = dict(head=HEAD, nq="%nq", kvrow="%kvrow", qrow="%qrow", group="%group", grow="%gbytes")
SPAN64 = SPAN | dict(head=64)
LOG2E = "0f3fb8aa3b"
SCALE = {128: "0f3db504f3", 64: "0f3e000000"}  # 1 / sqrt(head)
FAR = "0fc97423f0"  # -1e6: điểm của vị trí không được nhìn

PREP = """
.visible .entry <name>_prep(
    .param .u64 pqg, .param .u64 pk, .param .u64 pv, .param .u64 pqw, .param .u64 pkw, .param .u64 ptab,
    .param .u32 phalf, .param .u64 pqo, .param .u64 pko, .param .u64 pvo, .param .f32 peps
?span|    , .param .u32 pnq, .param .u32 pnkv, .param .u32 pnorm, .param .u32 ppairs, .param .u64 phost
)
{
?span|    // pnorm = 1: q/k RMSNorm. pnorm = 2: pqw holds one raw row (q, k, v) of bias to add. ppairs = 1: rotate (2i, 2i+1), stored as (i, i + half) like the rest.
?span|    // phost: pinned host memory that also gets the new K row, then the V row (one token only). 0: none.
?span|    .reg .pred %flag;
?span|    .reg .u64 %host, %first;
?span|    .reg .u32 %nq, %nkv, %raw, %kvrow, %qrow, %pairs;
?span|    ld.param.u32 %nq, [pnq];
?span|    ld.param.u32 %nkv, [pnkv];
?span|    shl.b32 %qrow, %nq, <qshift>;
?span|    shl.b32 %kvrow, %nkv, <kvshift>;
?span|    shl.b32 %raw, %nkv, <rawshift>;
?span|    add.u32 %raw, %raw, %qrow;
    .shared .align 4 .f32 fp_s[4];
    .shared .align 4 .f32 fp_x[<head>];
    .reg .pred %p, %isq, %lo, %in;
    .reg .f32 %x, %s, %t, %w, %a, %b, %sn, %cs, %eps;
    .reg .f16 %h;
    .reg .u32 %tx, %blk, %tok, %half, %i, %u, %kvh;
    .reg .u64 %src, %dst, %wt, %addr, %off, %t4, %sx, %ss, %tab, %va, %vb;
    mov.u32 %tx, %tid.x;
    mov.u32 %blk, %ctaid.x;
    mov.u32 %tok, %ctaid.y;
    mul.wide.u32 %t4, %tx, 4;
    setp.lt.u32 %isq, %blk, <nq>;
    @!%isq bra FP_K;
    ld.param.u64 %src, [pqg];
    ld.param.u64 %wt, [pqw];
    ld.param.u64 %dst, [pqo];
    mul.wide.u32 %off, %tok, <qrow>;
    add.u64 %dst, %dst, %off;
    add.u64 %dst, %dst, %t4;
    mul.wide.u32 %off, %blk, <hbytes>;
    add.u64 %dst, %dst, %off;
    bra FP_LOAD;
FP_K:
    sub.u32 %kvh, %blk, <nq>;
    ld.param.u64 %va, [pv];
    ld.param.u64 %vb, [pvo];
    ld.param.u64 %src, [pk];
    ld.param.u64 %wt, [pkw];
    ld.param.u64 %dst, [pko];
    mul.wide.u32 %off, %tok, <raw>;
    add.u64 %va, %va, %off;
    mul.wide.u32 %off, %tok, <kvrow>;
    add.u64 %vb, %vb, %off;
    add.u64 %dst, %dst, %off;
    mul.wide.u32 %off, %kvh, <hhalf>;
    add.u64 %vb, %vb, %off;
    add.u64 %dst, %dst, %off;
    mul.wide.u32 %off, %tx, 2;
    add.u64 %vb, %vb, %off;
    add.u64 %dst, %dst, %off;
    mul.wide.u32 %off, %kvh, <hbytes>;
    add.u64 %va, %va, %off;
    add.u64 %va, %va, %t4;
    ld.global.f32 %x, [%va];
?span|    ld.param.u32 %u, [pnorm];
?span|    setp.ne.u32 %flag, %u, 2;
?span|    @%flag bra FP_VALUE;
?span|    add.u32 %u, %blk, %nkv;
?span|    mad.lo.u32 %u, %u, <head>, %tx;
?span|    ld.param.u64 %addr, [pqw];
?span|    mul.wide.u32 %sx, %u, 4;
?span|    add.u64 %addr, %addr, %sx;
?span|    ld.global.f32 %w, [%addr];
?span|    add.f32 %x, %x, %w;
?span|FP_VALUE:
    cvt.rn.f16.f32 %h, %x;
    st.global.b16 [%vb], %h;
?span|    ld.param.u64 %host, [phost];
?span|    setp.eq.u64 %flag, %host, 0;
?span|    ld.param.u64 %first, [pvo];
?span|    sub.u64 %first, %vb, %first;
?span|    add.u64 %host, %host, %first;
?span|    mul.wide.u32 %first, %kvrow, 1;
?span|    add.u64 %host, %host, %first;
?span|    @!%flag st.global.b16 [%host], %h;
FP_LOAD:
    add.u64 %src, %src, %off;
    mul.wide.u32 %off, %tok, <raw>;
    add.u64 %src, %src, %off;
    add.u64 %src, %src, %t4;
    add.u64 %wt, %wt, %t4;
    ld.global.f32 %x, [%src];
?span|    mov.u64 %sx, fp_x;
?span|    ld.param.u32 %u, [pnorm];
?span|    setp.eq.u32 %flag, %u, 0;
?span|    @%flag bra FP_READY;
?span|    setp.ne.u32 %flag, %u, 2;
?span|    @%flag bra FP_NORM;
?span|    mad.lo.u32 %u, %blk, <head>, %tx;
?span|    ld.param.u64 %addr, [pqw];
?span|    mul.wide.u32 %off, %u, 4;
?span|    add.u64 %addr, %addr, %off;
?span|    ld.global.f32 %w, [%addr];
?span|    add.f32 %x, %x, %w;
?span|    bra FP_READY;
?span|FP_NORM:
    ld.global.f32 %w, [%wt];
    mul.f32 %s, %x, %x;
@sum bfly %s %t
    mov.u64 %ss, fp_s;
    mov.u64 %sx, fp_x;
    shr.u32 %u, %tx, 5;
    mul.wide.u32 %addr, %u, 4;
    add.u64 %addr, %ss, %addr;
    and.b32 %u, %tx, 31;
    setp.eq.u32 %p, %u, 0;
    @%p st.shared.f32 [%addr], %s;
    bar.sync 0;
    ld.shared.f32 %s, [%ss];
    ld.shared.f32 %t, [%ss+4];
    add.f32 %s, %s, %t;
?wide|    ld.shared.f32 %t, [%ss+8];
?wide|    add.f32 %s, %s, %t;
?wide|    ld.shared.f32 %t, [%ss+12];
?wide|    add.f32 %s, %s, %t;
    mul.f32 %s, %s, <inv>;
    ld.param.f32 %eps, [peps];
    add.f32 %s, %s, %eps;
    sqrt.rn.f32 %s, %s;
    div.rn.f32 %x, %x, %s;
    mul.f32 %x, %x, %w;
?span|FP_READY:
    add.u64 %addr, %sx, %t4;
    st.shared.f32 [%addr], %x;
    bar.sync 0;
    ld.param.u32 %half, [phalf];
    shl.b32 %u, %half, 1;
    setp.lt.u32 %in, %tx, %u;
    @!%in bra FP_OUT;
    setp.lt.u32 %lo, %tx, %half;
    mov.u32 %i, %tx;
    @!%lo sub.u32 %i, %tx, %half;
    ld.param.u64 %tab, [ptab];
    mul.lo.u32 %u, %tok, %half;
    add.u32 %u, %u, %i;
    mul.wide.u32 %off, %u, 8;
    add.u64 %tab, %tab, %off;
    ld.global.v2.f32 {%sn, %cs}, [%tab];
?span|    ld.param.u32 %pairs, [ppairs];
?span|    shl.b32 %i, %i, %pairs;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sx, %off;
    ld.shared.f32 %a, [%addr];
?span|    setp.ne.u32 %flag, %pairs, 0;
?span|    selp.u32 %u, 1, %half, %flag;
?span|    mul.wide.u32 %off, %u, 4;
?!span|    mul.wide.u32 %off, %half, 4;
    add.u64 %addr, %addr, %off;
    ld.shared.f32 %b, [%addr];
    @%lo mul.f32 %x, %a, %cs;
    @%lo mul.f32 %t, %b, %sn;
    @%lo sub.f32 %x, %x, %t;
    @!%lo mul.f32 %x, %a, %sn;
    @!%lo mul.f32 %t, %b, %cs;
    @!%lo add.f32 %x, %x, %t;
FP_OUT:
    @%isq st.global.f32 [%dst], %x;
    @%isq ret;
    cvt.rn.f16.f32 %h, %x;
    st.global.b16 [%dst], %h;
?span|    ld.param.u64 %host, [phost];
?span|    setp.eq.u64 %flag, %host, 0;
?span|    ld.param.u64 %first, [pko];
?span|    sub.u64 %first, %dst, %first;
?span|    add.u64 %host, %host, %first;
?span|    @!%flag st.global.b16 [%host], %h;
    ret;
}
"""

MERGE = """
?!span|.visible .entry <name>_merge(.param .u64 ppart, .param .u64 pout, .param .u32 pn)
?span|.visible .entry <name>_merge(.param .u64 ppart, .param .u64 pout, .param .u32 pn, .param .u32 pnq, .param .u64 psinks)
{
    .reg .pred %p;
    .reg .f32 %m, %t, %w, %a, %s, %acc, %sum;
    .reg .u32 %tx, %h, %tok, %n, %i, %u;
    .reg .u64 %first, %at, %out, %off, %step, %t4, %va;
?span|    .reg .u32 %nq, %qrow;
    mov.u32 %tx, %tid.x;
    mov.u32 %h, %ctaid.x;
    mov.u32 %tok, %ctaid.y;
    ld.param.u32 %n, [pn];
?span|    ld.param.u32 %nq, [pnq];
?span|    shl.b32 %qrow, %nq, <qshift>;
    ld.param.u64 %first, [ppart];
    mul.lo.u32 %u, %tok, %n;
    mad.lo.u32 %u, %u, <nq>, %h;
    mul.wide.u32 %off, %u, <part>;
    add.u64 %first, %first, %off;
?!span|    mov.u64 %step, <step>;
?span|    mul.wide.u32 %step, %nq, <part>;
    mul.wide.u32 %t4, %tx, 4;
    mov.f32 %m, 0fff800000;
    mov.u32 %i, 0;
    mov.u64 %at, %first;
FM_MAX:
    ld.global.f32 %t, [%at];
    max.f32 %m, %m, %t;
    add.u64 %at, %at, %step;
    add.u32 %i, %i, 1;
    setp.lt.u32 %p, %i, %n;
    @%p bra FM_MAX;
    mov.f32 %acc, 0f00000000;
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, 0;
    mov.u64 %at, %first;
FM_SUM:
    ld.global.v2.f32 {%t, %s}, [%at];
    add.u64 %va, %at, %t4;
    ld.global.f32 %a, [%va+16];
    sub.f32 %t, %t, %m;
    mul.f32 %t, %t, <log2e>;
    ex2.approx.ftz.f32 %w, %t;
    fma.rn.f32 %sum, %s, %w, %sum;
    fma.rn.f32 %acc, %a, %w, %acc;
    add.u64 %at, %at, %step;
    add.u32 %i, %i, 1;
    setp.lt.u32 %p, %i, %n;
    @%p bra FM_SUM;
?span|    // A sink is one more score per head whose value is zero.
?span|    ld.param.u64 %va, [psinks];
?span|    setp.eq.u64 %p, %va, 0;
?span|    @%p bra FM_DIV;
?span|    mul.wide.u32 %off, %h, 4;
?span|    add.u64 %va, %va, %off;
?span|    ld.global.f32 %t, [%va];
?span|    sub.f32 %t, %t, %m;
?span|    mul.f32 %t, %t, <log2e>;
?span|    ex2.approx.ftz.f32 %w, %t;
?span|    add.f32 %sum, %sum, %w;
?span|FM_DIV:
    div.rn.f32 %acc, %acc, %sum;
    ld.param.u64 %out, [pout];
    mul.wide.u32 %off, %tok, <qrow>;
    add.u64 %out, %out, %off;
    mul.wide.u32 %off, %h, <hbytes>;
    add.u64 %out, %out, %off;
    add.u64 %out, %out, %t4;
    st.global.f32 [%out], %acc;
    ret;
}
"""

HEADER = """
.visible .entry <name>_part(
    .param .u64 pq, .param .u64 pk, .param .u64 pv, .param .u64 ppart,
    .param .u32 pbase, .param .u32 pcount, .param .u32 pparts
?span|    , .param .u32 pnq, .param .u32 pnkv, .param .u32 pwindow
)
{
    .shared .align 16 .b8 fa_q[<smem>];
    .reg .pred %p, %any, %grow, %masked, %ok<4>;
    .reg .f32 %acc<128>, %c<16>, %m<4>, %nm<4>, %sum<4>, %x, %y, %r<4>;
    .reg .b32 %a<4>, %b<4>, %h;
    .reg .u32 %tx, %lane, %g, %col, %grp, %warp, %part, %parts, %tile, %count, %base, %npos, %least;
    .reg .u32 %len<4>, %split, %unit, %at, %last, %u, %i;
    .reg .s32 %go;
    .reg .u64 %q, %kb, %vb, %out, %off, %sm, %sa, %row<4>, %dst;
    mov.u32 %tx, %tid.x;
    and.b32 %lane, %tx, 31;
    shr.u32 %warp, %tx, 5;
    shr.u32 %g, %lane, 2;
    and.b32 %col, %lane, 3;
    shl.b32 %col, %col, 1;
?span|    .reg .pred %real;
?span|    .reg .u32 %nq, %nkv, %group, %qrow, %kvrow, %gbytes, %row, %per, %sub, %head, %block, %window, %from<4>, %late;
?span|    .reg .s32 %floor;
?span|    ld.param.u32 %window, [pwindow];
?span|    ld.param.u32 %nq, [pnq];
?span|    ld.param.u32 %nkv, [pnkv];
?span|    div.u32 %group, %nq, %nkv;
?span|    shl.b32 %qrow, %nq, <qshift>;
?span|    shl.b32 %kvrow, %nkv, <kvshift>;
?span|    shl.b32 %gbytes, %group, <qshift>;
?span|    mov.u32 %per, 8;
?span|    div.u32 %per, %per, %group;
?span|    shl.b32 %block, %per, 2;
?span|    div.u32 %sub, %g, %group;
?span|    rem.u32 %head, %g, %group;
    mov.u32 %u, %ctaid.x;
?!span|    and.b32 %grp, %u, <gmask>;
?!span|    shr.u32 %part, %u, <gshift>;
?span|    rem.u32 %grp, %u, %nkv;
?span|    div.u32 %part, %u, %nkv;
    mov.u32 %tile, %ctaid.y;
?!span|    shl.b32 %tile, %tile, 2;
?span|    mul.lo.u32 %tile, %tile, %block;
    ld.param.u32 %count, [pcount];
    ld.param.u32 %base, [pbase];
    ld.param.u32 %parts, [pparts];
    shl.b32 %parts, %parts, 3;
    mad.lo.u32 %split, %part, 8, %warp;
    mov.u64 %sm, fa_q;
"""


def loop_body(emit, shape):
    """Một đoạn 16 vị trí từ `%at`."""
    head, span = shape["head"], shape is not FIXED
    # K: cột của mảnh B là vị trí, mỗi luồng đọc cặp chiều liền nhau.
    for b in range(2):
        emit(f"add.u32 %u, %at, {8 * b};")
        emit("add.u32 %u, %u, %g;")
        emit("min.u32 %u, %u, %last;")
        emit(f"mul.wide.u32 %off, %u, {shape['kvrow']};")
        emit(f"add.u64 %row{b}, %kb, %off;")
    for i in range(16):
        emit(f"mov.f32 %c{i}, 0f00000000;")
    for k in range(head // 16):
        for b in range(2):
            for j in range(2):
                emit(f"ld.global.b32 %b{2 * b + j}, [%row{b}+{k * 32 + j * 16}];")
        for s in range(2):
            emit(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0,%a1,%a2,%a3}}, [%sa+{s * 32 * head + k * 32}];")
            for b in range(2):
                v = ",".join(f"%c{8 * s + 4 * b + i}" for i in range(4))
                emit("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     f"{{{v}}}, {{%a0,%a1,%a2,%a3}}, {{%b{2 * b},%b{2 * b + 1}}}, {{{v}}};")
    # Che vị trí sau token của hàng. `%c` thứ 8s + 4b + 2t + j: token 2s + t, vị trí at + 8b + col + j.
    emit("add.u32 %u, %at, 16;")
    emit("setp.gt.u32 %masked, %u, %least;")
    if span:
        emit("setp.lt.or.u32 %masked, %at, %late, %masked;")
    emit("@!%masked bra FA_SEEN;")
    for b in range(2):
        for j in range(2):
            emit(f"add.u32 %u, %at, {8 * b + j};")
            emit("add.u32 %u, %u, %col;")
            for tok in range(4):
                i = 8 * (tok // 2) + 4 * b + 2 * (tok % 2) + j
                emit(f"setp.ge.u32 %p, %u, %len{tok};")
                if span:
                    emit(f"setp.lt.or.u32 %p, %u, %from{tok}, %p;")
                emit(f"selp.f32 %c{i}, {FAR}, %c{i}, %p;")
    emit("FA_SEEN:")
    emit("setp.ne.u32 %grow, 0, 0;")
    for tok in range(4):
        at = [8 * (tok // 2) + 4 * b + 2 * (tok % 2) + j for b in range(2) for j in range(2)]
        emit(f"max.f32 %x, %c{at[0]}, %c{at[1]};")
        emit(f"max.f32 %y, %c{at[2]}, %c{at[3]};")
        emit("max.f32 %x, %x, %y;")
        for step in (2, 1):
            emit(f"shfl.sync.bfly.b32 %y, %x, {step}, 31, 0xffffffff;")
            emit("max.f32 %x, %x, %y;")
        emit(f"max.f32 %nm{tok}, %m{tok}, %x;")
        emit(f"setp.gt.or.f32 %grow, %nm{tok}, %m{tok}, %grow;")
    emit("vote.sync.any.pred %any, %grow, 0xffffffff;")
    emit("@!%any bra FA_KEEP;")
    for tok in range(4):
        emit(f"sub.f32 %x, %m{tok}, %nm{tok};")
        emit(f"mul.f32 %x, %x, {LOG2E};")
        emit(f"ex2.approx.ftz.f32 %r{tok}, %x;")
        emit(f"mul.f32 %sum{tok}, %sum{tok}, %r{tok};")
        emit(f"mov.f32 %m{tok}, %nm{tok};")
        for j in range(head // 8):
            for i in range(2):
                v = 64 * (tok // 2) + 4 * j + 2 * (tok % 2) + i
                emit(f"mul.f32 %acc{v}, %acc{v}, %r{tok};")
    emit("FA_KEEP:")
    for i in range(16):
        tok = 2 * (i // 8) + (i % 4) // 2
        emit(f"sub.f32 %x, %c{i}, %m{tok};")
        emit(f"mul.f32 %x, %x, {LOG2E};")
        emit(f"ex2.approx.ftz.f32 %c{i}, %x;")
        emit(f"add.f32 %sum{tok}, %sum{tok}, %c{i};")
    # V: hàng của mảnh B là vị trí, cột là chiều.
    for r, d in enumerate((0, 1, 8, 9)):
        emit(f"add.u32 %u, %at, {d};")
        emit("add.u32 %u, %u, %col;")
        emit("min.u32 %u, %u, %last;")
        emit(f"mul.wide.u32 %off, %u, {shape['kvrow']};")
        emit(f"add.u64 %row{r}, %vb, %off;")
    for i in range(8):
        # %w<0..7>: mảnh A của hai nhóm hàng.
        s, frag = i // 4, i % 4
        lo = 8 * s + 4 * (frag // 2) + 2 * (frag % 2)
        emit(f"cvt.rn.f16x2.f32 %w{i}, %c{lo + 1}, %c{lo};")
    for j in range(head // 8):
        for b in range(2):
            emit(f"ld.global.b16 %lo, [%row{2 * b}+{j * 16}];")
            emit(f"ld.global.b16 %hi, [%row{2 * b + 1}+{j * 16}];")
            emit(f"mov.b32 %b{b}, {{%lo, %hi}};")
        for s in range(2):
            v = ",".join(f"%acc{64 * s + 4 * j + i}" for i in range(4))
            a = ",".join(f"%w{4 * s + i}" for i in range(4))
            emit("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 f"{{{v}}}, {{{a}}}, {{%b0,%b1}}, {{{v}}};")


def before(emit, to, seen):
    """`to` = vị trí đầu tiên trong cửa sổ `%window` của một hàng nhìn các vị trí `< seen`."""
    emit(f"setp.gt.u32 %p, {seen}, %window;")
    emit(f"sub.u32 {to}, {seen}, %window;")
    emit(f"selp.u32 {to}, {to}, 0, %p;")


def slot_token(emit, slot, span):
    """`%u` = token của nhóm 8 hàng thứ `slot` ở luồng này."""
    if span:
        emit(f"mul.lo.u32 %u, %per, {slot};")
        emit("add.u32 %u, %u, %sub;")
        emit("add.u32 %u, %u, %tile;")
    else:
        emit(f"add.u32 %u, %tile, {slot};")


def load_row(emit, slot, j, head):
    """Đọc cặp giá trị q của hàng `8 slot + (512 / head) j + tx // (head / 2)` khi hàng đó có token và head thật."""
    emit(f"shr.u32 %row, %tx, {(head // 2).bit_length() - 1};")
    emit(f"add.u32 %row, %row, {512 // head * j};")
    emit("div.u32 %i, %row, %group;")
    emit("setp.ge.u32 %real, %i, %per;")
    emit(f"@%real bra FA_Q{slot}{j};")
    emit("rem.u32 %row, %row, %group;")
    emit(f"mad.lo.u32 %i, %per, {slot}, %i;")
    emit("add.u32 %u, %tile, %i;")
    emit("setp.ge.u32 %real, %u, %count;")
    emit(f"@%real bra FA_Q{slot}{j};")
    # `%q` đã trỏ vào token đầu khối, nhóm này, cột của luồng.
    emit("mul.wide.u32 %off, %i, %qrow;")
    emit("add.u64 %sa, %q, %off;")
    emit(f"mul.wide.u32 %off, %row, {head * 4};")
    emit("add.u64 %sa, %sa, %off;")
    emit("ld.global.v2.f32 {%x, %y}, [%sa];")


def part(at):
    span, head = at is not FIXED, at["head"]
    turns = 512 // head  # số hàng q mà 256 luồng đọc xong trong một lượt
    lines = []

    def emit(text):
        lines.append(text if text.endswith(":") else "    " + text)

    emit(".reg .b32 %w<8>;")
    emit(".reg .b16 %lo, %hi;")
    # Q nhân sẵn 1/sqrt(head), đổi FP16, vào bộ nhớ chia sẻ [32][head]. Hàng = token * 8 + head.
    emit("ld.param.u64 %q, [pq];")
    emit(f"shr.u32 %i, %tx, {(head // 2).bit_length() - 1};")
    emit(f"and.b32 %u, %tx, {head // 2 - 1};")
    emit(f"mul.wide.u32 %off, %grp, {at['grow']};")
    emit("add.u64 %q, %q, %off;")
    emit(f"mul.wide.u32 %off, %tile, {at['qrow']};")
    emit("add.u64 %q, %q, %off;")
    if not span:
        emit(f"mul.wide.u32 %off, %i, {HEAD * 4};")
        emit("add.u64 %q, %q, %off;")
    emit("mul.wide.u32 %off, %u, 8;")
    emit("add.u64 %q, %q, %off;")
    emit("mul.wide.u32 %off, %tx, 4;")
    emit("add.u64 %dst, %sm, %off;")
    for tok in range(TILE):
        slot_token(emit, tok, span)
        emit(f"setp.lt.u32 %ok{tok}, %u, %count;")
        if span:
            emit(f"setp.lt.and.u32 %ok{tok}, %sub, %per, %ok{tok};")
        emit("add.u32 %i, %base, %u;")
        emit("add.u32 %i, %i, 1;")
        emit(f"selp.u32 %len{tok}, %i, 0, %ok{tok};")
        if span:
            before(emit, f"%from{tok}", f"%len{tok}")
        for j in range(8 // turns):
            emit("mov.b32 %h, 0;")
            if span:
                load_row(emit, tok, j, head)
            else:
                emit(f"@!%ok{tok} bra FA_Q{tok}{j};")
                emit(f"ld.global.v2.f32 {{%x, %y}}, [%q+{tok * Q_ROW + j * 4 * HEAD * 4}];")
            emit(f"mul.f32 %x, %x, {SCALE[head]};")
            emit(f"mul.f32 %y, %y, {SCALE[head]};")
            emit("cvt.rn.f16x2.f32 %h, %y, %x;")
            emit(f"FA_Q{tok}{j}:")
            emit(f"st.shared.b32 [%dst+{(8 * tok + turns * j) * 2 * head}], %h;")
    emit("bar.sync 0;")
    if span:
        # Cả khối: token đầu và token cuối, giống nhau ở mọi luồng.
        emit("add.u32 %u, %tile, %block;")
        emit("setp.gt.u32 %real, %u, %count;")
        emit("min.u32 %u, %u, %count;")
        emit("add.u32 %npos, %base, %u;")
        emit("add.u32 %u, %base, %tile;")
        emit("add.u32 %u, %u, 1;")
        before(emit, "%i", "%u")
        emit("shr.u32 %i, %i, 4;")
        emit("mov.b32 %floor, %i;")
        emit("selp.u32 %least, 0, %u, %real;")
        before(emit, "%late", "%npos")
    else:
        emit("min.u32 %least, %len0, %len1;")
        emit("min.u32 %least, %least, %len2;")
        emit("min.u32 %least, %least, %len3;")
        emit("max.u32 %npos, %len0, %len1;")
        emit("max.u32 %npos, %npos, %len2;")
        emit("max.u32 %npos, %npos, %len3;")
    emit("sub.u32 %last, %npos, 1;")
    # Mỗi luồng chỉ hàng nào của khối 8x8 thứ lane/8 cho `ldmatrix.x4`.
    emit("and.b32 %u, %lane, 15;")
    emit(f"mul.wide.u32 %off, %u, {head * 2};")
    emit("add.u64 %sa, %sm, %off;")
    emit("shr.u32 %u, %lane, 4;")
    emit("mul.wide.u32 %off, %u, 16;")
    emit("add.u64 %sa, %sa, %off;")
    emit("ld.param.u64 %kb, [pk];")
    emit("ld.param.u64 %vb, [pv];")
    emit(f"mul.wide.u32 %off, %grp, {head * 2};")
    emit("add.u64 %kb, %kb, %off;")
    emit("add.u64 %vb, %vb, %off;")
    emit("mul.wide.u32 %off, %col, 2;")
    emit("add.u64 %kb, %kb, %off;")
    emit("mul.wide.u32 %off, %g, 2;")
    emit("add.u64 %vb, %vb, %off;")
    for i in range(128):
        emit(f"mov.f32 %acc{i}, 0f00000000;")
    for tok in range(4):
        emit(f"mov.f32 %m{tok}, {FAR};")
        emit(f"mov.f32 %sum{tok}, 0f00000000;")
    emit("shr.u32 %unit, %last, 4;")
    emit("setp.lt.u32 %p, %unit, %split;")
    emit("@%p bra FA_DONE;")
    emit("sub.u32 %unit, %unit, %split;")
    emit("div.u32 %unit, %unit, %parts;")
    emit("mad.lo.u32 %unit, %unit, %parts, %split;")
    if span:
        emit("mov.b32 %go, %unit;")
        emit("setp.lt.s32 %p, %go, %floor;")
        emit("@%p bra FA_DONE;")
    emit("FA_LOOP:")
    emit("shl.b32 %at, %unit, 4;")
    loop_body(emit, at)
    emit("sub.s32 %go, %unit, %parts;")
    emit("mov.b32 %unit, %go;")
    emit(f"setp.ge.s32 %p, %go, {'%floor' if span else 0};")
    emit("@%p bra FA_LOOP;")
    emit("FA_DONE:")
    emit("ld.param.u64 %out, [ppart];")
    for tok in range(4):
        for step in (2, 1):
            emit(f"shfl.sync.bfly.b32 %x, %sum{tok}, {step}, 31, 0xffffffff;")
            emit(f"add.f32 %sum{tok}, %sum{tok}, %x;")
        emit(f"@!%ok{tok} bra FA_ST{tok};")
        slot_token(emit, tok, span)
        emit("mad.lo.u32 %u, %u, %parts, %split;")
        emit(f"mul.lo.u32 %u, %u, {at['nq']};")
        emit(f"mad.lo.u32 %u, %grp, {at['group']}, %u;")
        emit(f"add.u32 %u, %u, {'%head' if span else '%g'};")
        emit(f"mul.wide.u32 %off, %u, {(head + 4) * 4};")
        emit("add.u64 %dst, %out, %off;")
        emit("setp.eq.u32 %p, %col, 0;")
        emit(f"@%p st.global.v2.f32 [%dst], {{%m{tok}, %sum{tok}}};")
        emit("mul.wide.u32 %off, %col, 4;")
        emit("add.u64 %dst, %dst, %off;")
        for j in range(head // 8):
            v = 64 * (tok // 2) + 4 * j + 2 * (tok % 2)
            emit(f"st.global.v2.f32 [%dst+{16 + j * 32}], {{%acc{v}, %acc{v + 1}}};")
        emit(f"FA_ST{tok}:")
    emit("ret;")
    return "\n".join(lines) + "\n}\n"


def kernels(name, at):
    head = at["head"]
    part_bytes, log = (head + 4) * 4, head.bit_length() - 1
    put = dict(
        name=name, span=at is not FIXED, wide=head == 128, head=str(head), hbytes=str(head * 4), hhalf=str(head * 2),
        inv={128: "0f3c000000", 64: "0f3c800000"}[head], qshift=str(log + 2), kvshift=str(log + 1), rawshift=str(log + 3),
        part=str(part_bytes), step=str(part_bytes * NQ), log2e=LOG2E, smem=str(NQ * head * 2), gmask=str(NKV - 1), gshift="2",
        nq=at["nq"], qrow=at["qrow"], kvrow=at["kvrow"], raw=str(RAW) if at is FIXED else "%raw",
    )
    return fill(PREP, **put) + fill(HEADER, **put) + part(at) + fill(MERGE, **put)


def main():
    head = "// Generated by gen_attn_full.py. Do not edit by hand.\n"
    write("attn_full.ptx", head + kernels("full", FIXED) + kernels("span", SPAN) + kernels("span64", SPAN64))


if __name__ == "__main__":
    main()
