"""Chọn 8 trong 256 expert trên card: `moe_route` (một token) và `moe_route_b` (cả lô).

Một warp giữ 256 logits, 8 giá trị mỗi luồng. Tám vòng, mỗi vòng lấy số lớn nhất rồi xoá nó khỏi danh
sách; bằng nhau thì chọn expert có số nhỏ hơn. `moe_route` còn tra bảng con trỏ để biết expert nào đã nằm
trên card. `gen_route_n.py` dựng bản nhiều token từ chính kernel này.
"""

from ptx_text import fill, warp

ROUTE = """
?!batch|// L17: MoE routing on the card, single warp (32 threads), 256 experts (8 per lane, e = lane + 32 j), top-8.
?!batch|// softmax (ex2.approx), top-8 by (p desc, index asc) like top_k_indices, weights p/mass (mass in pick
?!batch|// order), gain = sigmoid(sg . x); expert table row (32 B: gate, up, down, 0) -> hit/miss; batched pointer
?!batch|// tables gate/up n=18 (w @0, x @144, y @288), down n=9 (w @0, x @72, y @144); hits compacted into slots
?!batch|// 0..nh-1, empty slots get null w (block exits) and a = 0, down slots nh..7 zeroed; slot 8 = shared
?!batch|// (written only when psg_g != 0); a[8] = gain. rb: ids[8] u32, w[8] f32, hit[8] u32, nh.
?!batch|.visible .entry moe_route(
?batch|// Step A2: batched router for prefill. One 32-thread block per token (ctaid.x): the same
?batch|// softmax / top-8 / renorm / shared-gate sigmoid as moe_route, but no expert table: every
?batch|// routed expert is reported as a miss (hit flags 0) and the shared gain goes to pgain[token].
?batch|// rb row of a token: ids[8] weights[8] hits[8] nhit, stride 32 words.
?batch|.visible .entry moe_route_b(
    .param .u64 plog,
?!batch|    .param .u64 ptab,
    .param .u64 psg,
    .param .u64 px,
?!batch|    .param .u64 pg,
?!batch|    .param .u64 pu,
?!batch|    .param .u64 ph,
?!batch|    .param .u64 pd,
?!batch|    .param .u64 ptg,
?!batch|    .param .u64 ptd,
?!batch|    .param .u64 pa,
    .param .u64 prb,
?batch|    .param .u64 pgain,
    .param .u32 phid,
?!batch|    .param .u32 pint,
?!batch|    .param .u64 pshg,
?!batch|    .param .u64 pshu,
?!batch|    .param .u64 pshd
?batch|    .param .u32 pxs
)
{
    .reg .pred %q0, %q1, %q2, %ql0;
    .reg .f32 %v<8>, %p<8>, %pv<8>, %m, %e, %sm, %ov, %bv, %fv, %mass, %wr, %dd, %one, %f0;
    .reg .u32 %lane, %bi, %oi, %sel<8>, %hid, %int, %i, %k, %s, %nh, %id, %hit, %idx;
    .reg .u64 %log, %tab, %sg, %x, %g, %u, %h, %d, %tg, %td, %aw, %rb, %ad, %ent, %pg0, %pu0, %pd0, %z, %o1, %o2, %shg, %shu, %shd;

?batch|    .reg .u64 %gn, %toff;
?batch|    .reg .u32 %xs, %ty;
?batch|
    ld.param.u64 %log, [plog];
?!batch|    ld.param.u64 %tab, [ptab];
    ld.param.u64 %sg, [psg];
    ld.param.u64 %x, [px];
?!batch|    ld.param.u64 %g, [pg];
?!batch|    ld.param.u64 %u, [pu];
?!batch|    ld.param.u64 %h, [ph];
?!batch|    ld.param.u64 %d, [pd];
?!batch|    ld.param.u64 %tg, [ptg];
?!batch|    ld.param.u64 %td, [ptd];
?!batch|    ld.param.u64 %aw, [pa];
    ld.param.u64 %rb, [prb];
?batch|    ld.param.u64 %gn, [pgain];
    ld.param.u32 %hid, [phid];
?!batch|    ld.param.u32 %int, [pint];
?!batch|    ld.param.u64 %shg, [pshg];
?!batch|    ld.param.u64 %shu, [pshu];
?!batch|    ld.param.u64 %shd, [pshd];
?batch|    ld.param.u32 %xs, [pxs];
?batch|    mov.u32 %ty, %ctaid.x;
?batch|    mul.wide.u32 %toff, %ty, 1024;
?batch|    add.u64 %log, %log, %toff;
?batch|    mul.wide.u32 %toff, %ty, 128;
?batch|    add.u64 %rb, %rb, %toff;
?batch|    mul.wide.u32 %toff, %ty, 4;
?batch|    add.u64 %gn, %gn, %toff;
?batch|    mul.lo.u32 %xs, %xs, %ty;
?batch|    mul.wide.u32 %toff, %xs, 4;
?batch|    add.u64 %x, %x, %toff;
    mov.u32 %lane, %tid.x;
    setp.eq.u32 %ql0, %lane, 0;
    mov.f32 %one, 0f3f800000;
    mov.f32 %f0, 0f00000000;
    mov.u64 %z, 0;
    mul.wide.u32 %ad, %lane, 4;
    add.u64 %ad, %log, %ad;
<top8>
    // gain: sg . x
    mov.f32 %dd, 0f00000000;
    mov.u32 %i, %lane;
MW_DOT:
    setp.ge.u32 %q0, %i, %hid;
    @%q0 bra MW_DOTD;
    mul.wide.u32 %ad, %i, 4;
    add.u64 %o1, %sg, %ad;
    ld.global.f32 %fv, [%o1];
    add.u64 %o1, %x, %ad;
    ld.global.f32 %ov, [%o1];
    fma.rn.f32 %dd, %fv, %ov, %dd;
    add.u32 %i, %i, 32;
    bra MW_DOT;
MW_DOTD:
@sum bfly %dd %ov 0xffffffff
    mov.u32 %s, 0;
    @!%ql0 bra MW_L0D;
    neg.f32 %dd, %dd;
    mul.f32 %dd, %dd, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %dd, %dd;
    add.f32 %dd, %dd, %one;
    div.rn.f32 %dd, %one, %dd;
?!batch|    st.global.f32 [%aw+32], %dd;
?batch|    st.global.f32 [%gn], %dd;
    mov.f32 %mass, 0f00000000;
<mass>
    setp.gt.f32 %q0, %mass, 0f00000000;
?batch|    mov.u32 %hit, 0;
<picks>
?!batch|    st.global.u32 [%rb+96], %s;
?!batch|    // shared in slot 8 (only when batched)
?!batch|    setp.eq.u64 %q1, %shg, 0;
?!batch|    @%q1 bra MW_NOSH;
?!batch|    st.global.u64 [%tg+128], %shg;
?!batch|    st.global.u64 [%tg+136], %shu;
?!batch|    st.global.u64 [%tg+272], %x;
?!batch|    st.global.u64 [%tg+280], %x;
?!batch|    mul.lo.u32 %i, %int, 8;
?!batch|    mul.wide.u32 %ad, %i, 4;
?!batch|    add.u64 %o2, %g, %ad;
?!batch|    st.global.u64 [%tg+416], %o2;
?!batch|    add.u64 %o2, %u, %ad;
?!batch|    st.global.u64 [%tg+424], %o2;
?!batch|    st.global.u64 [%td+64], %shd;
?!batch|    add.u64 %o2, %h, %ad;
?!batch|    st.global.u64 [%td+136], %o2;
?!batch|    mul.lo.u32 %i, %hid, 8;
?!batch|    mul.wide.u32 %ad, %i, 4;
?!batch|    add.u64 %o2, %d, %ad;
?!batch|    st.global.u64 [%td+208], %o2;
?!batch|MW_NOSH:
?!batch|    mov.u32 %k, %s;
?!batch|MW_FL:
?!batch|    setp.ge.u32 %q1, %k, 8;
?!batch|    @%q1 bra MW_L0D;
?!batch|    mul.wide.u32 %ad, %k, 16;
?!batch|    add.u64 %o1, %tg, %ad;
?!batch|    st.global.u64 [%o1], %z;
?!batch|    st.global.u64 [%o1+8], %z;
?!batch|    mul.wide.u32 %ad, %k, 8;
?!batch|    add.u64 %o1, %td, %ad;
?!batch|    st.global.u64 [%o1], %z;
?!batch|    mul.wide.u32 %ad, %k, 4;
?!batch|    add.u64 %o1, %aw, %ad;
?!batch|    st.global.f32 [%o1], %f0;
?!batch|    add.u32 %k, %k, 1;
?!batch|    bra MW_FL;
?batch|    st.global.u32 [%rb+96], %hit;
MW_L0D:
?!batch|    shfl.sync.idx.b32 %nh, %s, 0, 31, 0xffffffff;
?!batch|    mul.lo.u32 %k, %nh, %hid;
?!batch|    add.u32 %k, %k, %lane;
?!batch|    shl.b32 %i, %hid, 3;
?!batch|MW_Z:
?!batch|    setp.ge.u32 %q1, %k, %i;
?!batch|    @%q1 bra MW_END;
?!batch|    mul.wide.u32 %ad, %k, 4;
?!batch|    add.u64 %o1, %d, %ad;
?!batch|    st.global.f32 [%o1], %f0;
?!batch|    add.u32 %k, %k, 32;
?!batch|    bra MW_Z;
?!batch|MW_END:
    ret;
}
"""

# Ghi expert thứ <k>; bản một token tra luôn bảng con trỏ và xếp expert có sẵn vào ô trống kế tiếp.
PICK = """    mov.u32 %id, %sel<k>;
    div.rn.f32 %wr, %pv<k>, %mass;
    selp.f32 %wr, %wr, %pv<k>, %q0;
?!batch|    mul.wide.u32 %ad, %id, 32;
?!batch|    add.u64 %ent, %tab, %ad;
?!batch|    ld.global.u64 %pg0, [%ent];
?!batch|    ld.global.u64 %pu0, [%ent+8];
?!batch|    ld.global.u64 %pd0, [%ent+16];
?!batch|    setp.ne.u64 %q2, %pg0, 0;
?!batch|    selp.u32 %hit, 1, 0, %q2;
    st.global.u32 [%rb+<id>], %id;
    st.global.f32 [%rb+<weight>], %wr;
    st.global.u32 [%rb+<hit>], %hit;
?!batch|    @!%q2 bra MW_N<k>;
?!batch|    mul.wide.u32 %ad, %s, 16;
?!batch|    add.u64 %o1, %tg, %ad;
?!batch|    st.global.u64 [%o1], %pg0;
?!batch|    st.global.u64 [%o1+8], %pu0;
?!batch|    st.global.u64 [%o1+144], %x;
?!batch|    st.global.u64 [%o1+152], %x;
?!batch|    mul.lo.u32 %i, %s, %int;
?!batch|    mul.wide.u32 %ad, %i, 4;
?!batch|    add.u64 %o2, %g, %ad;
?!batch|    st.global.u64 [%o1+288], %o2;
?!batch|    add.u64 %o2, %u, %ad;
?!batch|    st.global.u64 [%o1+296], %o2;
?!batch|    mul.wide.u32 %ad, %s, 8;
?!batch|    add.u64 %o1, %td, %ad;
?!batch|    st.global.u64 [%o1], %pd0;
?!batch|    mul.lo.u32 %i, %s, %int;
?!batch|    mul.wide.u32 %ad, %i, 4;
?!batch|    add.u64 %o2, %h, %ad;
?!batch|    st.global.u64 [%o1+72], %o2;
?!batch|    mul.lo.u32 %i, %s, %hid;
?!batch|    mul.wide.u32 %ad, %i, 4;
?!batch|    add.u64 %o2, %d, %ad;
?!batch|    st.global.u64 [%o1+144], %o2;
?!batch|    mul.wide.u32 %ad, %s, 4;
?!batch|    add.u64 %o1, %aw, %ad;
?!batch|    st.global.f32 [%o1], %wr;
?!batch|    add.u32 %s, %s, 1;
?!batch|MW_N<k>:
"""

# So với số lớn nhất của luồng bên cạnh; bằng nhau thì giữ expert có số nhỏ hơn.
BEST = """    shfl.sync.bfly.b32 %ov, %bv, <step>, 31, 0xffffffff;
    shfl.sync.bfly.b32 %oi, %bi, <step>, 31, 0xffffffff;
    setp.gt.f32 %q1, %ov, %bv;
    setp.eq.f32 %q2, %ov, %bv;
    setp.lt.and.u32 %q2, %oi, %bi, %q2;
    or.pred %q1, %q1, %q2;
    selp.f32 %bv, %ov, %bv, %q1;
    selp.b32 %bi, %oi, %bi, %q1;
"""


def softmax(per=8):
    """Đọc `per` logits của luồng vào `%v`, đổi ra xác suất `%p`."""
    out = "".join(f"    ld.global.f32 %v{j}, [%ad+{128 * j}];\n" for j in range(per))
    out += "    mov.f32 %m, %v0;\n"
    out += "".join(f"    max.f32 %m, %m, %v{j};\n" for j in range(1, per))
    out += warp("max", "bfly", "%m", "%ov")
    out += "    mov.f32 %sm, 0f00000000;\n"
    for j in range(per):
        out += f"""    sub.f32 %e, %v{j}, %m;
    mul.f32 %e, %e, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %p{j}, %e;
    add.f32 %sm, %sm, %p{j};
"""
    out += warp("sum", "bfly", "%sm", "%ov")
    return out + "".join(f"    div.rn.f32 %p{j}, %p{j}, %sm;\n" for j in range(per))


def best(k, per=8):
    """Vòng `k`: expert có xác suất lớn nhất vào `%sel`, `%pv`, rồi xoá nó khỏi danh sách."""
    out = f"""    // round {k}
    mov.f32 %bv, %p0;
    mov.u32 %bi, %lane;
"""
    for j in range(1, per):
        out += f"""    setp.gt.f32 %q1, %p{j}, %bv;
    selp.f32 %bv, %p{j}, %bv, %q1;
    add.u32 %idx, %lane, {32 * j};
    selp.b32 %bi, %idx, %bi, %q1;
"""
    out += "".join(fill(BEST, step=str(step)) for step in (16, 8, 4, 2, 1))
    out += f"""    mov.u32 %sel{k}, %bi;
    mov.f32 %pv{k}, %bv;
"""
    for j in range(per):
        out += f"""    add.u32 %idx, %lane, {32 * j};
    setp.eq.u32 %q1, %idx, %bi;
    selp.f32 %p{j}, 0fbf800000, %p{j}, %q1;
"""
    return out


def route(batch):
    """`moe_route_b` khi `batch`, ngược lại là `moe_route`."""
    picks = "".join(
        fill(PICK, batch=batch, k=str(k), id=str(4 * k), weight=str(32 + 4 * k), hit=str(64 + 4 * k))
        for k in range(8)
    )
    top8 = softmax() + "".join(best(k) for k in range(8))
    mass = "".join(f"    add.f32 %mass, %mass, %pv{k};\n" for k in range(8))
    return fill(ROUTE, batch=batch, top8=top8, picks=picks, mass=mass)
