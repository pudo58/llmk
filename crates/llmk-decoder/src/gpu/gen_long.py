"""Sinh long.ptx, hai kernel của chuỗi dài (exp/long.rs).

`kv_fill` bung hàng K/V 8 bit thành f32 vào vùng K/V trên card. Hộp nguồn nằm trong RAM ghim, `cap` là số hàng tối đa của hộp:

    [số hàng, 0, 0, 0] [ô đích u32 x cap] [hệ số f32 x 4 x cap] [K 512 byte, V 512 byte] x cap

Mỗi khối 256 luồng bung một hàng, mỗi luồng một từ 4 byte.

`pick_scan` chấm mọi khối của indexer cho 128 query, và ghi những khối đạt ngưỡng của từng query. Số nguyên
nên điểm trùng từng bit với `Index8::scan` trên CPU, kể cả phép so ngưỡng. Mỗi warp giữ 16 query trong thanh
ghi; bốn head của một query nằm ở bốn lượt nhân nên mỗi luồng tự cộng được điểm của mình.

    khoá   1.024 byte mỗi nhóm 8 khối, như Index8        hệ số  f32 x 8 mỗi nhóm
    query  512 byte (bốn head x 128)                      info   [bù x 4] [ngưỡng f32] [số khối] [0] [0]
    count  u32 mỗi 128 query                              hits   (điểm f32, query << 24 | khối) x cap mỗi 128 query

Chạy cạnh long.ptx.
"""
from pathlib import Path

FILL = """
.visible .entry kv_fill(.param .u64 pbox, .param .u64 pk, .param .u64 pv, .param .u32 pcap)
{
    .reg .pred %p;
    .reg .u32 %t, %r, %n, %cap, %slot, %h;
    .reg .s32 %w, %b<4>;
    .reg .f32 %s, %f<4>;
    .reg .u64 %box, %at, %off, %dst;
    mov.u32 %t, %tid.x;
    mov.u32 %r, %ctaid.x;
    ld.param.u64 %box, [pbox];
    ld.global.u32 %n, [%box];
    setp.ge.u32 %p, %r, %n;
    @%p ret;
    ld.param.u32 %cap, [pcap];
    add.u64 %box, %box, 16;
    mul.wide.u32 %off, %r, 4;
    add.u64 %at, %box, %off;
    ld.global.u32 %slot, [%at];
    mul.wide.u32 %off, %cap, 4;
    add.u64 %box, %box, %off;
    shr.u32 %h, %t, 6;
    mad.lo.u32 %h, %r, 4, %h;
    mul.wide.u32 %off, %h, 4;
    add.u64 %at, %box, %off;
    ld.global.f32 %s, [%at];
    mul.wide.u32 %off, %cap, 16;
    add.u64 %box, %box, %off;
    mad.lo.u32 %h, %r, 256, %t;
    mul.wide.u32 %off, %h, 4;
    add.u64 %at, %box, %off;
    ld.global.s32 %w, [%at];
""" + "".join(f"""    bfe.s32 %b{i}, %w, {8 * i}, 8;
    cvt.rn.f32.s32 %f{i}, %b{i};
    mul.rn.f32 %f{i}, %f{i}, %s;
""" for i in range(4)) + """    ld.param.u64 %dst, [pk];
    setp.lt.u32 %p, %t, 128;
    @%p bra PLACE;
    ld.param.u64 %dst, [pv];
PLACE:
    and.b32 %h, %t, 127;
    mad.lo.u32 %h, %slot, 128, %h;
    mul.wide.u32 %off, %h, 16;
    add.u64 %dst, %dst, %off;
    st.global.v4.f32 [%dst], {%f0, %f1, %f2, %f3};
    ret;
}
"""



def ascii_only(text):
    """PTX chỉ nhận ASCII nên bỏ các dòng chú thích."""
    return "\n".join(line for line in text.split("\n") if not line.strip().startswith("//"))


def scan():
    out = ["""
.visible .entry pick_scan(
    .param .u64 pkeys, .param .u64 pscale, .param .u64 pq, .param .u64 pinfo, .param .u64 pcount,
    .param .u64 phits, .param .u32 planes, .param .u32 pspan, .param .u32 pcap
)
{
    .reg .pred %p, %h<4>;
    .reg .u32 %t, %tile, %seg, %r, %c, %row, %lane, %end, %span, %cap, %i, %key<2>, %tag<4>, %at, %n<2>;
    .reg .u64 %keys, %scale, %q, %info, %count, %hits, %off, %kp, %sp, %dst;
    .reg .b32 %a<64>, %b<8>;
    .reg .s32 %v<4>, %bias<8>, %sum<4>, %zero;
    .reg .f32 %least<2>, %s<2>, %f<4>;
    mov.u32 %t, %tid.x;
    mov.u32 %tile, %ctaid.x;
    mov.u32 %seg, %ctaid.y;
    ld.param.u64 %keys, [pkeys];
    ld.param.u64 %scale, [pscale];
    ld.param.u64 %q, [pq];
    ld.param.u64 %info, [pinfo];
    ld.param.u64 %count, [pcount];
    ld.param.u64 %hits, [phits];
    ld.param.u32 %end, [planes];
    ld.param.u32 %span, [pspan];
    ld.param.u32 %cap, [pcap];
    mov.s32 %zero, 0;
    // Luồng giữ query r và r + 8 của warp, và khối 2c, 2c + 1 của nhóm. Khi nạp khoá thì r là số thứ tự khối.
    shr.u32 %r, %t, 2;
    and.b32 %r, %r, 7;
    and.b32 %c, %t, 3;
    shr.u32 %row, %t, 5;
    shl.b32 %row, %row, 4;
    add.u32 %row, %row, %r;
    shl.b32 %tag0, %row, 24;
    add.u32 %tag2, %tag0, 134217728;
    mad.lo.u32 %row, %tile, 128, %row;
    mul.wide.u32 %off, %row, 512;
    add.u64 %q, %q, %off;
    mul.wide.u32 %off, %c, 4;
    add.u64 %q, %q, %off;
    mul.wide.u32 %off, %row, 32;
    add.u64 %info, %info, %off;"""]
    emit = lambda s: out.append("    " + s)
    for h in range(4):
        for step in range(4):
            for half in range(2):
                for r in range(2):
                    at = r * 8 * 512 + h * 128 + step * 32 + half * 16
                    emit(f"ld.global.nc.b32 %a{h * 16 + step * 4 + half * 2 + r}, [%q+{at}];")
    for r in range(2):
        for h in range(4):
            emit(f"ld.global.nc.s32 %bias{r * 4 + h}, [%info+{r * 256 + h * 4}];")
        emit(f"ld.global.nc.f32 %least{r}, [%info+{r * 256 + 16}];")
        emit(f"ld.global.nc.u32 %n{r}, [%info+{r * 256 + 20}];")
    out.append("""    mul.wide.u32 %off, %tile, 4;
    add.u64 %count, %count, %off;
    mul.lo.u32 %i, %tile, %cap;
    mul.wide.u32 %off, %i, 8;
    add.u64 %hits, %hits, %off;
    mul.lo.u32 %lane, %seg, %span;
    add.u32 %i, %lane, %span;
    min.u32 %end, %end, %i;
    mul.wide.u32 %off, %lane, 1024;
    add.u64 %kp, %keys, %off;
    mad.lo.u32 %i, %c, 8, %r;
    mul.wide.u32 %off, %i, 4;
    add.u64 %kp, %kp, %off;
    mul.wide.u32 %off, %lane, 32;
    add.u64 %sp, %scale, %off;
    mul.wide.u32 %off, %c, 8;
    add.u64 %sp, %sp, %off;
    mul.lo.u32 %key0, %lane, 8;
    mad.lo.u32 %key0, %c, 2, %key0;
LANE:
    setp.ge.u32 %p, %lane, %end;
    @%p bra DONE;""")
    for step in range(4):
        for half in range(2):
            emit(f"ld.global.nc.b32 %b{step * 2 + half}, [%kp+{step * 256 + half * 128}];")
    emit("ld.global.nc.v2.f32 {%s0, %s1}, [%sp];")
    for i in range(4):
        emit(f"mov.s32 %sum{i}, 0;")
    for h in range(4):
        for i in range(4):
            emit(f"mov.s32 %v{i}, 0;")
        for step in range(4):
            a = ", ".join(f"%a{h * 16 + step * 4 + i}" for i in range(4))
            emit("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%v0, %v1, %v2, %v3}, "
                 f"{{{a}}}, {{%b{step * 2}, %b{step * 2 + 1}}}, {{%v0, %v1, %v2, %v3}};")
        for i in range(4):
            emit(f"sub.s32 %v{i}, %v{i}, %bias{i // 2 * 4 + h};")
            emit(f"max.s32 %v{i}, %v{i}, %zero;")
            emit(f"add.s32 %sum{i}, %sum{i}, %v{i};")
    emit("add.u32 %key1, %key0, 1;")
    for i in range(4):
        emit(f"cvt.rn.f32.s32 %f{i}, %sum{i};")
        emit(f"mul.rn.f32 %f{i}, %f{i}, %s{i % 2};")
        emit(f"setp.lt.u32 %h{i}, %key{i % 2}, %n{i // 2};")
        emit(f"setp.ge.and.f32 %h{i}, %f{i}, %least{i // 2}, %h{i};")
    for i in range(4):
        emit(f"@%h{i} atom.global.add.u32 %at, [%count], 1;")
        emit(f"@%h{i} setp.lt.u32 %h{i}, %at, %cap;")
        emit("mul.wide.u32 %off, %at, 8;")
        emit("add.u64 %dst, %hits, %off;")
        emit(f"or.b32 %i, %tag{i // 2 * 2}, %key{i % 2};")
        emit("mov.b32 %tag1, %i;")
        emit(f"@%h{i} st.global.f32 [%dst], %f{i};")
        emit(f"@%h{i} st.global.u32 [%dst+4], %tag1;")
    out.append("""    add.u64 %kp, %kp, 1024;
    add.u64 %sp, %sp, 32;
    add.u32 %key0, %key0, 8;
    add.u32 %lane, %lane, 1;
    bra LANE;
DONE:
    ret;
}
""")
    return "\n".join(out)


if __name__ == "__main__":
    Path(__file__).with_name("long.ptx").write_text(
        "// Generated by gen_long.py. Do not edit.\n" + ascii_only(FILL + scan()), encoding="ascii", newline="\n"
    )
