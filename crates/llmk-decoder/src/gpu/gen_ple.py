"""Sinh ple.ptx: PLE lớp 1 của prefill theo lô trên card, trùng bit với `exp/ple.rs`.

Mọi phép f32 dùng `.rn` không `.ftz` và không gộp FMA: cùng thứ tự nhân/cộng với bản CPU
(`rms_norm` cộng tuần tự, `pre_conv`, conv nhân quả). `exp` tính như `math::exp_neg` (Taylor
bậc 10 trên f64). Ca `exp_neg` gọi `x.exp()` của CPU (ngoài (-87, 0], hoặc kết quả sát ranh giới
làm tròn f32) được ghi vào danh sách khó để host tính rồi vá. Chạy cạnh ple.ptx.
"""
import struct
from pathlib import Path


def f64(text):
    """Hằng f64 dạng PTX, phân tích từ đúng chuỗi thập phân của bản Rust."""
    return "0d%016X" % struct.unpack("<Q", struct.pack("<d", float(text)))[0]


def f64_div(a, b):
    return "0d%016X" % struct.unpack("<Q", struct.pack("<d", a / b))[0]


LOG2_E = f64("1.4426950408889634")
SHIFT = f64("6755399441055744.0")
LN2_HI = f64("6.931471803691238e-1")
LN2_LO = f64("1.9082149292705877e-10")
TAYLOR = [f64_div(1.0, 3628800.0)]
COEF = [f64_div(1.0, d) for d in (362880.0, 40320.0, 5040.0, 720.0, 120.0, 24.0, 6.0)]
COEF += [f64("0.5"), f64("1.0"), f64("1.0")]
ONE = "0f3F800000"
ZERO = "0f00000000"
MINUS_87 = "0fC2AE0000"
EPS6 = "0f%08X" % struct.unpack("<I", struct.pack("<f", 1e-6))[0]


def exp_neg(tag):
    """%ey = exp_neg(%ex); nhảy tới {tag}_HARD khi CPU phải tính `x.exp()`."""
    lines = [
        f"    setp.gt.f32 %q0, %ex, {MINUS_87};",
        f"    setp.le.f32 %q1, %ex, {ZERO};",
        "    and.pred %q0, %q0, %q1;",
        f"    @!%q0 bra {tag}_HARD;",
        "    cvt.f64.f32 %d0, %ex;",
        f"    mul.rn.f64 %d1, %d0, {LOG2_E};",
        f"    add.rn.f64 %d1, %d1, {SHIFT};",
        f"    sub.rn.f64 %d1, %d1, {SHIFT};",
        f"    mul.rn.f64 %d2, %d1, {LN2_HI};",
        "    sub.rn.f64 %d2, %d0, %d2;",
        f"    mul.rn.f64 %d3, %d1, {LN2_LO};",
        "    sub.rn.f64 %d2, %d2, %d3;",
        f"    mov.f64 %d3, {TAYLOR[0]};",
    ]
    for c in COEF:
        lines.append("    mul.rn.f64 %d3, %d3, %d2;")
        lines.append(f"    add.rn.f64 %d3, %d3, {c};")
    lines += [
        "    cvt.rzi.s64.f64 %l0, %d1;",
        "    add.s64 %l0, %l0, 1023;",
        "    shl.b64 %l0, %l0, 52;",
        "    mov.b64 %d4, %l0;",
        "    mul.rn.f64 %d3, %d3, %d4;",
        "    mov.b64 %l1, %d3;",
        "    and.b64 %l1, %l1, 536870911;",
        "    sub.u64 %l1, %l1, 268431360;",
        "    setp.le.u64 %q0, %l1, 8192;",
        f"    @%q0 bra {tag}_HARD;",
        "    cvt.rn.f32.f64 %ey, %d3;",
    ]
    return "\n".join(lines)


def sigmoid(src, dst, tag):
    """%{dst} = math::sigmoid(%{src}); ca khó nhảy tới {tag}_HARD."""
    return "\n".join([
        f"    setp.ge.f32 %q2, %{src}, {ZERO};",
        f"    @%q2 neg.f32 %ex, %{src};",
        f"    @!%q2 mov.f32 %ex, %{src};",
        exp_neg(tag),
        f"    add.rn.f32 %d32, {ONE}, %ey;",
        f"    @%q2 div.rn.f32 %{dst}, {ONE}, %d32;",
        f"    @!%q2 div.rn.f32 %{dst}, %ey, %d32;",
    ])


REGS = """    .reg .pred %p, %q0, %q1, %q2;
    .reg .f64 %d0, %d1, %d2, %d3, %d4;
    .reg .s64 %l0;
    .reg .u64 %l1;
    .reg .f32 %ex, %ey, %d32;"""


def hard(tag, idx, val, after):
    """Ghi (idx, val) vào danh sách khó (đếm ở [hard], chỉ số từ +16, giá trị sau `cap` chỉ số)."""
    return f"""{tag}_HARD:
    ld.param.u64 %hp, [phard];
    ld.param.u32 %cap, [pcap];
    atom.global.add.u32 %slot, [%hp], 1;
    setp.ge.u32 %p, %slot, %cap;
    @%p bra {after};
    mul.wide.u32 %ho, %slot, 4;
    add.u64 %ho, %ho, %hp;
    st.global.u32 [%ho+16], %{idx};
    mul.wide.u32 %hv, %cap, 4;
    add.u64 %ho, %ho, %hv;
    st.global.f32 [%ho+16], %{val};
    bra {after};"""


def sumsq(base, out, tag):
    """%{out} = tổng v*v tuần tự trên `hidden` phần tử từ %{base} (như `rms_norm`)."""
    return f"""    mov.f32 %{out}, {ZERO};
    mov.u64 %a, %{base};
    mov.u32 %i, 0;
{tag}:
    ld.global.f32 %v0, [%a];
    ld.global.f32 %v1, [%a+4];
    ld.global.f32 %v2, [%a+8];
    ld.global.f32 %v3, [%a+12];
    mul.rn.f32 %v0, %v0, %v0;
    add.rn.f32 %{out}, %{out}, %v0;
    mul.rn.f32 %v1, %v1, %v1;
    add.rn.f32 %{out}, %{out}, %v1;
    mul.rn.f32 %v2, %v2, %v2;
    add.rn.f32 %{out}, %{out}, %v2;
    mul.rn.f32 %v3, %v3, %v3;
    add.rn.f32 %{out}, %{out}, %v3;
    add.u64 %a, %a, 16;
    add.u32 %i, %i, 4;
    setp.lt.u32 %p, %i, %hid;
    @%p bra {tag};"""


def inv_rms(ss, out):
    """%{out} = 1 / sqrt(ss / hidden + eps) như `rms_norm`."""
    return f"""    div.rn.f32 %{out}, %{ss}, %hf;
    add.rn.f32 %{out}, %{out}, %eps;
    sqrt.rn.f32 %{out}, %{out};
    div.rn.f32 %{out}, {ONE}, %{out};"""


GATE = f"""
// One thread per (token, HC stream): PLE gate as in pre_conv (key norm, query norm of the
// residual, dot, sigmoid). Hard exp cases record (index, sigmoid arg); gate 0 until host fixes it.
.visible .entry ple_gate(
    .param .u64 pk, .param .u64 pr, .param .u64 pwk, .param .u64 pwq, .param .u64 pgate,
    .param .u64 phard, .param .u32 pm, .param .u32 phc, .param .u32 phid, .param .f32 peps,
    .param .f32 pscale, .param .u32 pcap
)
{{
{REGS}
    .reg .u32 %idx, %t, %s, %m, %hc, %hid, %i, %u, %cap, %slot;
    .reg .u64 %a, %k0, %r0, %wk, %wq, %b, %c, %hp, %ho, %hv;
    .reg .f32 %hf, %eps, %scale, %ssk, %ssq, %sck, %scq, %dot, %v0, %v1, %v2, %v3, %score, %mag,
        %sg, %arg, %g;
    mov.u32 %idx, %ctaid.x;
    mov.u32 %u, %tid.x;
    mad.lo.u32 %idx, %idx, 128, %u;
    ld.param.u32 %m, [pm];
    ld.param.u32 %hc, [phc];
    ld.param.u32 %hid, [phid];
    mul.lo.u32 %u, %m, %hc;
    setp.ge.u32 %p, %idx, %u;
    @%p bra DONE;
    ld.param.f32 %eps, [peps];
    ld.param.f32 %scale, [pscale];
    cvt.rn.f32.u32 %hf, %hid;
    div.u32 %t, %idx, %hc;
    rem.u32 %s, %idx, %hc;
    mul.lo.u32 %u, %t, %hc;
    add.u32 %u, %u, %s;
    mul.lo.u32 %u, %u, %hid;
    mul.wide.u32 %b, %u, 4;
    ld.param.u64 %k0, [pk];
    add.u64 %k0, %k0, %b;
    ld.param.u64 %r0, [pr];
    add.u64 %r0, %r0, %b;
    mul.lo.u32 %u, %s, %hid;
    mul.wide.u32 %c, %u, 4;
    ld.param.u64 %wk, [pwk];
    add.u64 %wk, %wk, %c;
    ld.param.u64 %wq, [pwq];
    add.u64 %wq, %wq, %c;
{sumsq("k0", "ssk", "SSK")}
{inv_rms("ssk", "sck")}
{sumsq("r0", "ssq", "SSQ")}
{inv_rms("ssq", "scq")}
    mov.f32 %dot, {ZERO};
    mov.u32 %i, 0;
DOT:
    mul.wide.u32 %b, %i, 4;
    add.u64 %a, %k0, %b;
    ld.global.f32 %v0, [%a];
    mul.rn.f32 %v0, %v0, %sck;
    add.u64 %a, %wk, %b;
    ld.global.f32 %v1, [%a];
    mul.rn.f32 %v0, %v0, %v1;
    add.u64 %a, %r0, %b;
    ld.global.f32 %v2, [%a];
    mul.rn.f32 %v2, %v2, %scq;
    add.u64 %a, %wq, %b;
    ld.global.f32 %v3, [%a];
    mul.rn.f32 %v2, %v2, %v3;
    mul.rn.f32 %v0, %v0, %v2;
    add.rn.f32 %dot, %dot, %v0;
    add.u32 %i, %i, 1;
    setp.lt.u32 %p, %i, %hid;
    @%p bra DOT;
    mul.rn.f32 %score, %dot, %scale;
    abs.f32 %mag, %score;
    max.f32 %mag, %mag, {EPS6};
    sqrt.rn.f32 %mag, %mag;
    copysign.f32 %sg, %score, {ONE};
    setp.nan.f32 %p, %score, %score;
    @%p mov.f32 %sg, %score;
    mul.rn.f32 %arg, %sg, %mag;
{sigmoid("arg", "g", "G")}
    bra STORE;
{hard("G", "idx", "arg", "ZERO_G")}
ZERO_G:
    mov.f32 %g, {ZERO};
STORE:
    ld.param.u64 %a, [pgate];
    mul.wide.u32 %b, %idx, 4;
    add.u64 %a, %a, %b;
    st.global.f32 [%a], %g;
DONE:
    ret;
}}
"""

NORM = f"""
// One thread per (token, HC stream): gated = value * gate, normed = rms_norm(gated, conv norm).
// pn points at the first row of this part in the normed ring.
.visible .entry ple_norm(
    .param .u64 pv, .param .u64 pgate, .param .u64 pwc, .param .u64 pg, .param .u64 pn,
    .param .u32 pm, .param .u32 phc, .param .u32 phid, .param .f32 peps
)
{{
    .reg .pred %p;
    .reg .u32 %idx, %t, %s, %m, %hc, %hid, %i, %u;
    .reg .u64 %a, %v0p, %g0, %n0, %wc, %b, %c;
    .reg .f32 %hf, %eps, %gate, %ss, %sc, %v0, %v1;
    mov.u32 %idx, %ctaid.x;
    mov.u32 %u, %tid.x;
    mad.lo.u32 %idx, %idx, 128, %u;
    ld.param.u32 %m, [pm];
    ld.param.u32 %hc, [phc];
    ld.param.u32 %hid, [phid];
    mul.lo.u32 %u, %m, %hc;
    setp.ge.u32 %p, %idx, %u;
    @%p bra DONE;
    ld.param.f32 %eps, [peps];
    cvt.rn.f32.u32 %hf, %hid;
    div.u32 %t, %idx, %hc;
    rem.u32 %s, %idx, %hc;
    ld.param.u64 %a, [pgate];
    mul.wide.u32 %b, %idx, 4;
    add.u64 %a, %a, %b;
    ld.global.f32 %gate, [%a];
    mul.lo.u32 %u, %t, %hid;
    mul.wide.u32 %b, %u, 4;
    ld.param.u64 %v0p, [pv];
    add.u64 %v0p, %v0p, %b;
    mul.lo.u32 %u, %t, %hc;
    add.u32 %u, %u, %s;
    mul.lo.u32 %u, %u, %hid;
    mul.wide.u32 %b, %u, 4;
    ld.param.u64 %g0, [pg];
    add.u64 %g0, %g0, %b;
    ld.param.u64 %n0, [pn];
    add.u64 %n0, %n0, %b;
    mul.lo.u32 %u, %s, %hid;
    mul.wide.u32 %c, %u, 4;
    ld.param.u64 %wc, [pwc];
    add.u64 %wc, %wc, %c;
    mov.f32 %ss, 0f00000000;
    mov.u32 %i, 0;
GATED:
    mul.wide.u32 %b, %i, 4;
    add.u64 %a, %v0p, %b;
    ld.global.f32 %v0, [%a];
    mul.rn.f32 %v0, %v0, %gate;
    add.u64 %a, %g0, %b;
    st.global.f32 [%a], %v0;
    mul.rn.f32 %v1, %v0, %v0;
    add.rn.f32 %ss, %ss, %v1;
    add.u32 %i, %i, 1;
    setp.lt.u32 %p, %i, %hid;
    @%p bra GATED;
{inv_rms("ss", "sc")}
    mov.u32 %i, 0;
NORMED:
    mul.wide.u32 %b, %i, 4;
    add.u64 %a, %v0p, %b;
    ld.global.f32 %v0, [%a];
    mul.rn.f32 %v0, %v0, %gate;
    mul.rn.f32 %v0, %v0, %sc;
    add.u64 %a, %wc, %b;
    ld.global.f32 %v1, [%a];
    mul.rn.f32 %v0, %v0, %v1;
    add.u64 %a, %n0, %b;
    st.global.f32 [%a], %v0;
    add.u32 %i, %i, 1;
    setp.lt.u32 %p, %i, %hid;
    @%p bra NORMED;
DONE:
    ret;
}}
"""

CONV = f"""
// One thread per (token, channel): causal conv over the normed ring (row hist + t - lag), SiLU,
// residual += gated + silu. Hard exp cases record (index, conv sum) and skip the add.
.visible .entry ple_conv(
    .param .u64 pn, .param .u64 pw, .param .u64 pg, .param .u64 pres, .param .u64 phard,
    .param .u32 pm, .param .u32 pwidth, .param .u32 pkern, .param .u32 pdil, .param .u32 phist,
    .param .u32 pcap
)
{{
{REGS}
    .reg .u32 %idx, %t, %ch, %m, %width, %kern, %dil, %hist, %k, %lag, %row, %u, %cap, %slot;
    .reg .u64 %a, %b, %hp, %ho, %hv;
    .reg .f32 %sum, %w, %x, %sig, %y, %g;
    mov.u32 %idx, %ctaid.x;
    mov.u32 %u, %tid.x;
    mad.lo.u32 %idx, %idx, 128, %u;
    ld.param.u32 %m, [pm];
    ld.param.u32 %width, [pwidth];
    mul.lo.u32 %u, %m, %width;
    setp.ge.u32 %p, %idx, %u;
    @%p bra DONE;
    ld.param.u32 %kern, [pkern];
    ld.param.u32 %dil, [pdil];
    ld.param.u32 %hist, [phist];
    div.u32 %t, %idx, %width;
    rem.u32 %ch, %idx, %width;
    mov.f32 %sum, {ZERO};
    mov.u32 %k, 0;
TAP:
    sub.u32 %lag, %kern, 1;
    sub.u32 %lag, %lag, %k;
    mul.lo.u32 %lag, %lag, %dil;
    add.u32 %row, %hist, %t;
    sub.u32 %row, %row, %lag;
    mad.lo.u32 %u, %row, %width, %ch;
    mul.wide.u32 %b, %u, 4;
    ld.param.u64 %a, [pn];
    add.u64 %a, %a, %b;
    ld.global.f32 %x, [%a];
    mad.lo.u32 %u, %kern, %ch, %k;
    mul.wide.u32 %b, %u, 4;
    ld.param.u64 %a, [pw];
    add.u64 %a, %a, %b;
    ld.global.f32 %w, [%a];
    mul.rn.f32 %w, %w, %x;
    add.rn.f32 %sum, %sum, %w;
    add.u32 %k, %k, 1;
    setp.lt.u32 %p, %k, %kern;
    @%p bra TAP;
{sigmoid("sum", "sig", "C")}
    mul.rn.f32 %y, %sum, %sig;
    mul.wide.u32 %b, %idx, 4;
    ld.param.u64 %a, [pg];
    add.u64 %a, %a, %b;
    ld.global.f32 %g, [%a];
    add.rn.f32 %y, %g, %y;
    ld.param.u64 %a, [pres];
    add.u64 %a, %a, %b;
    ld.global.f32 %g, [%a];
    add.rn.f32 %g, %g, %y;
    st.global.f32 [%a], %g;
    bra DONE;
{hard("C", "idx", "sum", "DONE")}
DONE:
    ret;
}}
"""

FIX = """
// Fix-up for ple_conv hard cases: residual[idx] += gated[idx] + silu (silu from the host).
.visible .entry ple_fix(
    .param .u64 pg, .param .u64 pres, .param .u64 phard, .param .u32 pn, .param .u32 pcap
)
{
    .reg .pred %p;
    .reg .u32 %j, %u, %n, %cap, %idx;
    .reg .u64 %a, %b, %hp;
    .reg .f32 %s, %g, %r;
    mov.u32 %j, %ctaid.x;
    mov.u32 %u, %tid.x;
    mad.lo.u32 %j, %j, 128, %u;
    ld.param.u32 %n, [pn];
    setp.ge.u32 %p, %j, %n;
    @%p bra DONE;
    ld.param.u32 %cap, [pcap];
    ld.param.u64 %hp, [phard];
    mul.wide.u32 %b, %j, 4;
    add.u64 %a, %hp, %b;
    ld.global.u32 %idx, [%a+16];
    mul.wide.u32 %b, %cap, 4;
    add.u64 %a, %a, %b;
    ld.global.f32 %s, [%a+16];
    mul.wide.u32 %b, %idx, 4;
    ld.param.u64 %a, [pg];
    add.u64 %a, %a, %b;
    ld.global.f32 %g, [%a];
    add.rn.f32 %s, %g, %s;
    ld.param.u64 %a, [pres];
    add.u64 %a, %a, %b;
    ld.global.f32 %r, [%a];
    add.rn.f32 %r, %r, %s;
    st.global.f32 [%a], %r;
DONE:
    ret;
}
"""


if __name__ == "__main__":
    Path(__file__).with_name("ple.ptx").write_text(
        "// Generated by gen_ple.py. Do not edit.\n" + GATE + NORM + CONV + FIX,
        encoding="ascii", newline="\n",
    )
