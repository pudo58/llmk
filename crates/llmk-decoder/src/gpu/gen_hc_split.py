"""Generate hc_split.ptx: FP16 error-free split + split-K kernels for batched HC MMA.

Error-free FP16 splitting with power-of-two scaling S = 2^11 = 2048:
  x_hi = fp16(x),  x_lo_scaled = fp16((x - f32(x_hi)) * 2048.0),
  x ~= x_hi + 2^-11 * x_lo_scaled.
Sources:
  - Dekker (1971) / Ozaki et al. (2012), Mukunoki et al. (2020): error-free splitting for GEMM.
  - Markidis et al. (2018): FP16 Tensor Core residual refinement.
  - Ootomo & Yokota (2022), "Recovering Single Precision Accuracy from Tensor Cores while
    Surpassing the FP32 Theoretical Peak Performance", IJHPCA 2022 (eq. 3: scaling residual
    by 2^11 prevents FP16 subnormal underflow for |x|, |w| in [2^-14, 2^-3] without overflow).

Kernels generated into hc_split.ptx (ASCII, LF):
  1. dequant_split      derived verbatim from gemv.ptx::dequant; outputs (W_hi, W_lo_scaled).
  2. cast_rows_split    splits F32 rows into padded (X_hi, X_lo_scaled) F16 rows.
  3. mma_proj_acc       32x32 warp (64x64 CTA) MMA accumulating y += alpha * (X @ W^T) in FP32.
  4. mma_proj_splitk    32x32 warp (64x64 CTA) MMA split along K (gridDim.z = splits) -> part.
  5. mma_splitk_reduce  deterministic FP32 sum over splits, write alpha*sum or y += alpha*sum.

Run: python gen_hc_split.py
"""

from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
GEMV_PTX = HERE / "gemv.ptx"
OUT_PTX = HERE / "hc_split.ptx"

SCALE_2048_HEX = "0f45000000"  # 2048.0f = 2^11


def extract_entry(text: str, name: str) -> str:
    head = f".visible .entry {name}(\n"
    assert text.count(head) == 1, f"expected exactly one {name} entry in gemv.ptx"
    start = text.index(head)
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def sub_once(body: str, old: str, new: str) -> str:
    count = body.count(old)
    assert count == 1, f"expected 1 match, got {count} for:\n{old}"
    return body.replace(old, new)


def gen_dequant_split(gemv_text: str) -> str:
    src = extract_entry(gemv_text, "dequant")
    k = sub_once(
        src,
        ".visible .entry dequant(\n"
        "    .param .u64 psrc,\n"
        "    .param .u64 pdst,\n"
        "    .param .u32 pkind\n"
        ")\n",
        "// Derived from gemv.ptx::dequant. Splits FP32 weight w into (W_hi, W_lo_scaled)\n"
        "// with S = 2^11 = 2048 scaling (Ootomo & Yokota 2022, eq. 3).\n"
        ".visible .entry dequant_split(\n"
        "    .param .u64 psrc,\n"
        "    .param .u64 pdst_hi,\n"
        "    .param .u64 pdst_lo,\n"
        "    .param .u32 pkind\n"
        ")\n",
    )
    k = sub_once(
        k,
        "    .reg .b16 %h;\n",
        "    .reg .b16 %h, %hlo;\n",
    )
    k = sub_once(
        k,
        "    .reg .f32 %d, %dmin, %w, %scf, %mnf, %nibf, %sub, %sf, %qf;\n",
        "    .reg .f32 %d, %dmin, %w, %scf, %mnf, %nibf, %sub, %sf, %qf, %whi, %wrem;\n",
    )
    k = sub_once(
        k,
        "    .reg .u64 %src, %dst, %bid, %base, %addr, %out, %stride, %tx64;\n",
        "    .reg .u64 %src, %dst, %dst_lo, %bid, %base, %addr, %out, %out_lo, %stride, %tx64;\n",
    )
    k = sub_once(
        k,
        "    ld.param.u64 %src, [psrc];\n"
        "    ld.param.u64 %dst, [pdst];\n"
        "    ld.param.u32 %kind, [pkind];\n",
        "    ld.param.u64 %src, [psrc];\n"
        "    ld.param.u64 %dst, [pdst_hi];\n"
        "    ld.param.u64 %dst_lo, [pdst_lo];\n"
        "    ld.param.u32 %kind, [pkind];\n",
    )
    k = sub_once(
        k,
        "store:\n"
        "    cvt.rn.f16.f32 %h, %w;\n"
        "    mov.u64 %stride, 512;\n"
        "    mul.lo.u64 %out, %bid, %stride;\n"
        "    cvt.u64.u32 %tx64, %tx;\n"
        "    mov.u64 %stride, 2;\n"
        "    mul.lo.u64 %addr, %tx64, %stride;\n"
        "    add.u64 %out, %out, %addr;\n"
        "    add.u64 %out, %dst, %out;\n"
        "    st.global.b16 [%out], %h;\n"
        "    ret;\n",
        "store:\n"
        "    cvt.rn.f16.f32 %h, %w;\n"
        "    cvt.f32.f16 %whi, %h;\n"
        "    sub.f32 %wrem, %w, %whi;\n"
        f"    mul.f32 %wrem, %wrem, {SCALE_2048_HEX};\n"
        "    cvt.rn.f16.f32 %hlo, %wrem;\n"
        "    mov.u64 %stride, 512;\n"
        "    mul.lo.u64 %out, %bid, %stride;\n"
        "    cvt.u64.u32 %tx64, %tx;\n"
        "    mov.u64 %stride, 2;\n"
        "    mul.lo.u64 %addr, %tx64, %stride;\n"
        "    add.u64 %out, %out, %addr;\n"
        "    add.u64 %out_lo, %dst_lo, %out;\n"
        "    add.u64 %out, %dst, %out;\n"
        "    st.global.b16 [%out], %h;\n"
        "    st.global.b16 [%out_lo], %hlo;\n"
        "    ret;\n",
    )
    # Verify the Q4_K / Q6_K dequantization body is byte-identical to gemv.ptx::dequant.
    mid_src = src[src.index("    mov.u32 %tx, %tid.x;\n"):src.index("store:\n")]
    mid_new = k[k.index("    mov.u32 %tx, %tid.x;\n"):k.index("store:\n")]
    assert mid_src == mid_new, "dequant body diverged from gemv.ptx"
    return k


CAST_ROWS_SPLIT = f"""
// Split F32 rows into padded F16 (X_hi, X_lo_scaled) with S = 2^11 = 2048 scaling
// (Ootomo & Yokota 2022, eq. 3). Pad rows t >= m with 0.
.visible .entry cast_rows_split(
    .param .u64 px, .param .u64 py_hi, .param .u64 py_lo,
    .param .u32 pm, .param .u32 pk, .param .u32 ps)
{{
    .reg .u32 %t,%i,%j,%k,%s,%m;
    .reg .b16 %h0,%h1,%l0,%l1;
    .reg .b32 %hhi,%hlo;
    .reg .u64 %x,%yhi,%ylo,%a;
    .reg .pred %valid;
    .reg .f32 %u,%v,%uh,%vh,%ur,%vr;
    ld.param.u64 %x,[px];
    ld.param.u64 %yhi,[py_hi];
    ld.param.u64 %ylo,[py_lo];
    ld.param.u32 %m,[pm];
    ld.param.u32 %k,[pk];
    ld.param.u32 %s,[ps];
    mov.u32 %i,%ctaid.x;
    mov.u32 %j,%tid.x;
    mov.u32 %t,%ctaid.y;
    mad.lo.u32 %i,%i,128,%j;
    shl.b32 %i,%i,1;
    mad.lo.u32 %j,%t,%s,%i;
    mul.wide.u32 %a,%j,4;
    add.u64 %x,%x,%a;
    mad.lo.u32 %j,%t,%k,%i;
    mul.wide.u32 %a,%j,2;
    add.u64 %yhi,%yhi,%a;
    add.u64 %ylo,%ylo,%a;
    setp.lt.u32 %valid,%t,%m;
    mov.b32 %hhi,0;
    mov.b32 %hlo,0;
    @!%valid bra cast_split_store;
    ld.global.v2.f32 {{%u,%v}},[%x];
    cvt.rn.f16.f32 %h0,%u;
    cvt.rn.f16.f32 %h1,%v;
    mov.b32 %hhi,{{%h0,%h1}};
    cvt.f32.f16 %uh,%h0;
    cvt.f32.f16 %vh,%h1;
    sub.f32 %ur,%u,%uh;
    sub.f32 %vr,%v,%vh;
    mul.f32 %ur,%ur,{SCALE_2048_HEX};
    mul.f32 %vr,%vr,{SCALE_2048_HEX};
    cvt.rn.f16.f32 %l0,%ur;
    cvt.rn.f16.f32 %l1,%vr;
    mov.b32 %hlo,{{%l0,%l1}};
cast_split_store:
    st.global.b32 [%yhi],%hhi;
    st.global.b32 [%ylo],%hlo;
    ret;
}}
"""


def regs(kind: str, start: int, count: int) -> str:
    return "{" + ",".join(f"%{kind}{i}" for i in range(start, start + count)) + "}"


def emit_mma_loop(lines: list[str], label: str, limit_reg: str) -> None:
    emit = lambda s: lines.append("    " + s)
    lines.append(label + ":")
    for i in range(4):
        for j in range(2):
            emit(f"ld.global.b32 %a{4 * (i // 2) + i % 2 + 2 * j},[%a_ptr{i}+{16 * j}];")
        emit(f"add.u64 %a_ptr{i},%a_ptr{i},32;")
    for j in range(4):
        for b in range(2):
            emit(f"ld.global.b32 %b{b},[%b_ptr{j}+{16 * b}];")
        emit(f"add.u64 %b_ptr{j},%b_ptr{j},32;")
        for i in range(2):
            v = regs("v", 4 * (i * 4 + j), 4)
            emit(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                f"{v},{regs('a', 4 * i, 4)},{{%b0,%b1}},{v};"
            )
    emit("add.u32 %l,%l,16;")
    emit(f"setp.lt.u32 %valid,%l,{limit_reg};")
    emit(f"@%valid bra {label};")


def gen_mma_proj_acc() -> str:
    lines = [
        """
// Warp 32x32, block 128 (CTA 64x64). Accumulates y += alpha * (X @ W^T) in FP32.
// X[M,K] and W[N,K] are row-major f16; Y[M,N] is row-major f32.
.visible .entry mma_proj_acc(
    .param .u64 px, .param .u64 pw, .param .u64 py,
    .param .u32 pm, .param .u32 pn, .param .u32 pk, .param .f32 palpha)
{
    .reg .u64 %x,%w,%y,%off,%stride,%a_ptr<4>,%b_ptr<4>;
    .reg .u32 %m,%n,%k,%tx,%warp,%g,%p,%r,%c,%i,%j,%l;
    .reg .pred %valid;
    .reg .b32 %a<8>,%b<2>;
    .reg .f32 %v<32>,%alpha,%o0,%o1;
    ld.param.u64 %x,[px];
    ld.param.u64 %w,[pw];
    ld.param.u64 %y,[py];
    ld.param.u32 %m,[pm];
    ld.param.u32 %n,[pn];
    ld.param.u32 %k,[pk];
    ld.param.f32 %alpha,[palpha];
    mov.u32 %tx,%tid.x;
    shr.u32 %warp,%tx,5;
    shr.u32 %g,%tx,2;
    and.b32 %g,%g,7;
    and.b32 %p,%tx,3;
    shl.b32 %p,%p,1;
    mov.u32 %r,%ctaid.x;
    mov.u32 %c,%ctaid.y;
    and.b32 %i,%warp,1;
    shr.u32 %j,%warp,1;
    mad.lo.u32 %r,%r,2,%i;
    mad.lo.u32 %c,%c,2,%j;
    mad.lo.u32 %r,%r,32,%g;
    mul.lo.u32 %c,%c,32;
    add.u32 %j,%c,%g;
    mul.wide.u32 %stride,%k,16;"""
    ]
    emit = lambda s: lines.append("    " + s)
    for base, row, reg in [("x", "r", "a"), ("w", "j", "b")]:
        emit(f"mad.lo.u32 %i,%{row},%k,%p;")
        emit("mul.wide.u32 %off,%i,2;")
        emit(f"add.u64 %{reg}_ptr0,%{base},%off;")
        for i in range(1, 4):
            emit(f"add.u64 %{reg}_ptr{i},%{reg}_ptr{i - 1},%stride;")
    for i in range(32):
        emit(f"mov.f32 %v{i},0f00000000;")
    emit("mov.u32 %l,0;")
    emit_mma_loop(lines, "mma_proj_acc_loop", "%k")
    emit("add.u32 %c,%c,%p;")
    for i in range(4):
        emit(f"add.u32 %i,%r,{8 * i};")
        emit("setp.lt.u32 %valid,%i,%m;")
        emit(f"@!%valid bra mma_proj_acc_skip{i};")
        emit("mad.lo.u32 %j,%i,%n,%c;")
        emit("mul.wide.u32 %off,%j,4;")
        emit("add.u64 %off,%off,%y;")
        for j in range(4):
            b = 4 * ((i // 2) * 4 + j) + 2 * (i % 2)
            emit(f"ld.global.v2.f32 {{%o0,%o1}},[%off+{32 * j}];")
            emit(f"fma.rn.f32 %o0,%alpha,%v{b},%o0;")
            emit(f"fma.rn.f32 %o1,%alpha,%v{b + 1},%o1;")
            emit(f"st.global.v2.f32 [%off+{32 * j}],{{%o0,%o1}};")
        lines.append(f"mma_proj_acc_skip{i}:")
    return "\n".join(lines) + "\n    ret;\n}\n"


def gen_mma_proj_splitk() -> str:
    lines = [
        """
// Warp 32x32, block 128 (CTA 64x64), split-K along gridDim.z.
// X[M,K] and W[N,K] are row-major f16; part[S,M,N] is row-major f32.
// K = splits * k_seg, k_seg is a positive multiple of 16.
.visible .entry mma_proj_splitk(
    .param .u64 px, .param .u64 pw, .param .u64 ppart,
    .param .u32 pm, .param .u32 pn, .param .u32 pk, .param .u32 pk_seg)
{
    .reg .u64 %x,%w,%y,%off,%stride,%soff,%a_ptr<4>,%b_ptr<4>;
    .reg .u32 %m,%n,%k,%kseg,%s,%k0,%kp,%mn,%tx,%warp,%g,%p,%r,%c,%i,%j,%l;
    .reg .pred %valid;
    .reg .b32 %a<8>,%b<2>;
    .reg .f32 %v<32>;
    ld.param.u64 %x,[px];
    ld.param.u64 %w,[pw];
    ld.param.u64 %y,[ppart];
    ld.param.u32 %m,[pm];
    ld.param.u32 %n,[pn];
    ld.param.u32 %k,[pk];
    ld.param.u32 %kseg,[pk_seg];
    mov.u32 %tx,%tid.x;
    shr.u32 %warp,%tx,5;
    shr.u32 %g,%tx,2;
    and.b32 %g,%g,7;
    and.b32 %p,%tx,3;
    shl.b32 %p,%p,1;
    mov.u32 %r,%ctaid.x;
    mov.u32 %c,%ctaid.y;
    mov.u32 %s,%ctaid.z;
    and.b32 %i,%warp,1;
    shr.u32 %j,%warp,1;
    mad.lo.u32 %r,%r,2,%i;
    mad.lo.u32 %c,%c,2,%j;
    mad.lo.u32 %r,%r,32,%g;
    mul.lo.u32 %c,%c,32;
    add.u32 %j,%c,%g;
    mul.lo.u32 %k0,%s,%kseg;
    add.u32 %kp,%k0,%p;
    mul.wide.u32 %stride,%k,16;"""
    ]
    emit = lambda s: lines.append("    " + s)
    for base, row, reg in [("x", "r", "a"), ("w", "j", "b")]:
        emit(f"mad.lo.u32 %i,%{row},%k,%kp;")
        emit("mul.wide.u32 %off,%i,2;")
        emit(f"add.u64 %{reg}_ptr0,%{base},%off;")
        for i in range(1, 4):
            emit(f"add.u64 %{reg}_ptr{i},%{reg}_ptr{i - 1},%stride;")
    for i in range(32):
        emit(f"mov.f32 %v{i},0f00000000;")
    emit("mov.u32 %l,0;")
    emit_mma_loop(lines, "mma_proj_splitk_loop", "%kseg")
    emit("mul.lo.u32 %mn,%m,%n;")
    emit("mul.wide.u32 %soff,%s,%mn;")
    emit("shl.b64 %soff,%soff,2;")
    emit("add.u64 %y,%y,%soff;")
    emit("add.u32 %c,%c,%p;")
    for i in range(4):
        emit(f"add.u32 %i,%r,{8 * i};")
        emit("setp.lt.u32 %valid,%i,%m;")
        emit("mad.lo.u32 %j,%i,%n,%c;")
        emit("mul.wide.u32 %off,%j,4;")
        emit("add.u64 %off,%off,%y;")
        for j in range(4):
            v = regs("v", 4 * ((i // 2) * 4 + j) + 2 * (i % 2), 2)
            emit(f"@%valid st.global.v2.f32 [%off+{32 * j}],{v};")
    return "\n".join(lines) + "\n    ret;\n}\n"


MMA_SPLITK_REDUCE = """
// Deterministic FP32 reduction across split-K partials: sum s=0..splits in fixed order,
// then write alpha * sum (pacc == 0) or fma(alpha, sum, y) (pacc != 0).
.visible .entry mma_splitk_reduce(
    .param .u64 ppart, .param .u64 py,
    .param .u32 ptotal, .param .u32 psplits,
    .param .f32 palpha, .param .u32 pacc)
{
    .reg .pred %p, %pacc_flag;
    .reg .u32 %idx, %total, %splits, %s, %acc_flag, %cta, %tx;
    .reg .u64 %part, %y, %addr, %stride, %off;
    .reg .f32 %sum, %val, %alpha, %old;

    ld.param.u64 %part, [ppart];
    ld.param.u64 %y, [py];
    ld.param.u32 %total, [ptotal];
    ld.param.u32 %splits, [psplits];
    ld.param.f32 %alpha, [palpha];
    ld.param.u32 %acc_flag, [pacc];
    mov.u32 %cta, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %cta, 256, %tx;
    setp.ge.u32 %p, %idx, %total;
    @%p bra mma_sk_done;

    setp.ne.u32 %pacc_flag, %acc_flag, 0;
    mul.wide.u32 %stride, %total, 4;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %part, %off;
    mov.f32 %sum, 0f00000000;
    mov.u32 %s, 0;
mma_sk_loop:
    setp.ge.u32 %p, %s, %splits;
    @%p bra mma_sk_store;
    ld.global.f32 %val, [%addr];
    add.f32 %sum, %sum, %val;
    add.u64 %addr, %addr, %stride;
    add.u32 %s, %s, 1;
    bra mma_sk_loop;
mma_sk_store:
    add.u64 %addr, %y, %off;
    @%pacc_flag bra mma_sk_acc;
    mul.f32 %sum, %alpha, %sum;
    st.global.f32 [%addr], %sum;
    ret;
mma_sk_acc:
    ld.global.f32 %old, [%addr];
    fma.rn.f32 %old, %alpha, %sum, %old;
    st.global.f32 [%addr], %old;
mma_sk_done:
    ret;
}
"""

SPECIAL_REGS = {
    "%tid.x", "%tid.y", "%tid.z",
    "%ctaid.x", "%ctaid.y", "%ctaid.z",
    "%ntid.x", "%ntid.y", "%ntid.z",
    "%nctaid.x", "%nctaid.y", "%nctaid.z",
}


def verify_ptx(text: str) -> None:
    """Basic static checks on generated PTX: ASCII, LF, declared regs/params/labels."""
    assert text.isascii(), "PTX must be pure ASCII"
    assert "\r" not in text, "PTX must use LF line endings"
    entries = re.split(r"(?=\.visible \.entry )", text)
    found = []
    for chunk in entries:
        if not chunk.startswith(".visible .entry "):
            continue
        m = re.match(r"\.visible \.entry (\w+)\(([^)]*)\)\s*\{(.*?)\n\}", chunk, re.S)
        assert m, f"malformed entry header:\n{chunk[:200]}"
        name, param_str, body = m.groups()
        found.append(name)
        params = set(re.findall(r"\.param\s+\.\w+\s+(\w+)", param_str))
        declared_regs = set()
        labels = set()
        for raw_line in body.splitlines():
            line = raw_line.split("//", 1)[0].strip()
            if not line:
                continue
            if line.endswith(":"):
                lbl = line[:-1].strip()
                assert lbl not in labels, f"{name}: duplicate label {lbl}"
                labels.add(lbl)
                continue
            assert line.endswith(";"), f"{name}: missing semicolon: {line}"
            if line.startswith(".reg "):
                rest = re.sub(r"^\.reg\s+\.\w+\s+", "", line[:-1])
                for item in rest.split(","):
                    item = item.strip()
                    vm = re.match(r"(%\w+)<(\d+)>$", item)
                    if vm:
                        base, cnt = vm.group(1), int(vm.group(2))
                        for idx in range(cnt):
                            declared_regs.add(f"{base}{idx}")
                    else:
                        declared_regs.add(item)
                continue
            for pm in re.findall(r"ld\.param\.\w+\s+%\w+\s*,\s*\[(\w+)\]", line):
                assert pm in params, f"{name}: undeclared param {pm}"
            for bm in re.findall(r"\bbra\s+(\w+)\s*;", line):
                assert bm in labels or f"\n{bm}:" in body, f"{name}: missing label {bm}"
            for rm in re.findall(r"%[a-zA-Z0-9_.]+", line):
                assert rm in declared_regs or rm in SPECIAL_REGS, (
                    f"{name}: undeclared reg {rm} in: {line}"
                )
    expected = [
        "dequant_split",
        "cast_rows_split",
        "mma_proj_acc",
        "mma_proj_splitk",
        "mma_splitk_reduce",
    ]
    assert found == expected, f"unexpected entries: {found}"


def main() -> None:
    raw = GEMV_PTX.read_bytes()
    assert b"\r\n" not in raw, "gemv.ptx must use LF before generating PTX"
    gemv_text = raw.decode("ascii")
    header = (
        "// Generated by gen_hc_split.py. Do not edit by hand.\n"
        "// Error-free FP16 split (S = 2^11 = 2048, Ootomo & Yokota 2022 / Dekker-Ozaki)\n"
        "// and split-K MMA kernels for batched HC prefill (LLMK_GPU_HC_MMA=3/4/5).\n"
    )
    output = (
        header
        + gen_dequant_split(gemv_text)
        + CAST_ROWS_SPLIT
        + gen_mma_proj_acc()
        + gen_mma_proj_splitk()
        + MMA_SPLITK_REDUCE
    )
    verify_ptx(output)
    OUT_PTX.write_bytes(output.encode("ascii"))
    print(f"wrote {OUT_PTX.name}: {len(output)} bytes, {output.count(chr(10))} lines")


if __name__ == "__main__":
    main()
