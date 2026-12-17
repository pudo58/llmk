"""Generate hc_reord.ptx: FP32 summation-order control kernels for batched HC prefill.

Control experiment for LLMK_GPU_HC_MMA=6 (up+down), =7 (up only), =8 (up+down, S <= 4):
  - Pure FP32 arithmetic on CUDA cores (no FP16 conversion, no Tensor Core MMA).
  - Exact Q4_K / Q6_K dequantization and per-block lane dot products are extracted
    verbatim from gemv.ptx::q4gemm8 and gemv.ptx::q6gemm8 (which are bit-identical
    per block/lane to q4gemmr / q6gemm8).
  - Only the summation order changes (deterministic, no atomicAdd):
      1. Across super-blocks b: contiguous split-K segments [b_start, b_end) with
         S = 8 (mode 6) or 4 (mode 8) for K = 8192 (4 or 8 super-blocks per segment, vs stride-4
         interleaved warps in q4gemmr and stride-8 interleaved half-warps in q6gemm8).
      2. Across lanes within a warp / half-warp (also changes K = 256 where nblocks = 1):
         - q4gemm_sk: 8 contiguous 4-lane groups via shfl.down(1, 2), then fixed
           sequential sum P0 -> P1 -> ... -> P7 via shfl.idx(4..28) (vs stride-16/8/4/2/1
           binary tree in q4gemmr / q4gemm8).
         - q6gemm_sk: independent 16-lane half-warp reduction via shfl.down(1, 2, 4, 8)
           (never merging half-warps before lane reduction, vs shfl.down(16, 8, 4, 2, 1)
           in q6gemm8).
      3. Across the S segments in shared memory: fixed sequential sum s = 0..S-1.

Kernels generated into hc_reord.ptx (ASCII, LF):
  1. q4gemm_sk  Q4_K multi-vector FP32 (256 threads = 8 warps, tile = 8 vectors).
  2. q6gemm_sk  Q6_K multi-vector FP32 (128 threads = 4 warps = 8 half-warps, tile = 8).

Run: python crates/llmk-decoder/src/gpu/gen_hc_reord.py
"""

from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
GEMV_PTX = HERE / "gemv.ptx"
OUT_PTX = HERE / "hc_reord.ptx"

TILE = 8


def extract_entry(text: str, name: str) -> str:
    head = f".visible .entry {name}(\n"
    assert text.count(head) == 1, f"expected exactly one {name} entry in gemv.ptx"
    start = text.index(head)
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def extract_between(text: str, start_marker: str, end_marker: str) -> str:
    assert text.count(start_marker) == 1, f"expected 1 start marker: {start_marker!r}"
    assert text.count(end_marker) == 1, f"expected 1 end marker: {end_marker!r}"
    s = text.index(start_marker)
    e = text.index(end_marker, s)
    assert s < e, "end marker preceded start marker"
    return text[s:e]


def vector_prologue(tile: int) -> str:
    out = f"""    ld.param.u64 %w, [pw];
    ld.param.u64 %x, [px];
    ld.param.u64 %y, [py];
    ld.param.u32 %cols, [pcols];
    ld.param.u32 %rows, [prows];
    ld.param.u32 %split, [psplit];
    ld.param.u32 %mcount, [pm];
    mov.u32 %u0, %ctaid.y;
    mul.lo.u32 %mbase, %u0, {tile};
"""
    for k in range(tile):
        out += f"""    add.u32 %u1, %mbase, {k};
    setp.lt.u32 %pv{k}, %u1, %mcount;
    mul.wide.u32 %addr, %u1, %cols;
    shl.b64 %addr, %addr, 2;
    add.u64 %xb{k}, %x, %addr;
    mul.wide.u32 %addr, %u1, %rows;
    shl.b64 %addr, %addr, 2;
    add.u64 %yb{k}, %y, %addr;
    mov.f32 %acc{k}, 0f00000000;
"""
    return out


def gen_q4gemm_sk(gemv_text: str) -> str:
    src = extract_entry(gemv_text, "q4gemm8")
    body = extract_between(
        src,
        "    mul.wide.u32 %addr, %b, 144;\n",
        "    add.u32 %b, %b, %split;\n",
    )
    assert body.count("q4gemm8_v") == 2 * TILE, "unexpected q4gemm8 vector label count"
    body_sk = body.replace("q4gemm8_v", "q4gemm_sk_v")
    assert body_sk.replace("q4gemm_sk_v", "q4gemm8_v") == body, "q4 body diverged"

    out = f"""
// Derived verbatim from gemv.ptx::q4gemm8 for Q4_K dequant and per-block lane dots.
// 256 threads = 8 warps, tile = {TILE} vectors, psplit in {{1, 2, 4, 8}}.
// Contiguous split-K segments [b_start, b_end) + 8-group contiguous lane reduction
// + sequential warp reduction in shared memory. Deterministic, no atomicAdd.
.visible .entry q4gemm_sk(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 pcols,
    .param .u32 prows,
    .param .u32 psplit,
    .param .u32 pm
)
{{
    .shared .align 16 .f32 red[{8 * TILE}];
    .reg .pred %pvalid, %pin, %p0, %phi, %plane0, %pfirst, %pv<{TILE}>;
    .reg .b16 %h0, %h1;
    .reg .f32 %d, %dmin, %t0, %t1, %t2, %t3, %other, %sum;
    .reg .f32 %acc<{TILE}>, %x<8>, %qv<8>;
    .reg .f32 %sq<2>, %sx<2>;
    .reg .u32 %tix, %warp, %lane, %split, %rpb, %row, %rows, %cols, %nblocks, %part;
    .reg .u32 %b, %bend, %u0, %u1, %u2, %u3, %u4, %u5, %u6, %w0, %w1, %q, %l, %j, %is;
    .reg .u32 %sc0, %sc1, %m0, %m1, %mbase, %mcount, %col;
    .reg .u64 %w, %x, %y, %rowbase, %base, %addr, %xaddr, %r64, %stride, %xb<{TILE}>, %yb<{TILE}>;

"""
    out += vector_prologue(TILE)
    out += """    mov.u32 %tix, %tid.x;
    shr.u32 %warp, %tix, 5;
    and.b32 %lane, %tix, 31;
    mov.u32 %u0, 8;
    div.u32 %rpb, %u0, %split;
    div.u32 %row, %warp, %split;
    rem.u32 %part, %warp, %split;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, %rpb, %row;
    setp.lt.u32 %pvalid, %row, %rows;
    shr.u32 %nblocks, %cols, 8;
    mul.wide.u32 %stride, %nblocks, 144;
    cvt.u64.u32 %r64, %row;
    mul.lo.u64 %addr, %r64, %stride;
    add.u64 %rowbase, %w, %addr;
    // Contiguous split-K segment [b_start, b_end) for this warp.
    mul.lo.u32 %u0, %part, %nblocks;
    div.u32 %b, %u0, %split;
    add.u32 %u1, %part, 1;
    mul.lo.u32 %u0, %u1, %nblocks;
    div.u32 %bend, %u0, %split;
    // Lane mapping inside 256-element super-block (identical to q4gemm8 / q4gemmr).
    shr.u32 %j, %lane, 3;
    and.b32 %l, %lane, 7;
    shl.b32 %l, %l, 2;
    setp.ge.u32 %phi, %j, 2;
    shl.b32 %is, %j, 1;
    @!%pvalid bra q4gemm_sk_reduce;
q4gemm_sk_loop:
    setp.ge.u32 %p0, %b, %bend;
    @%p0 bra q4gemm_sk_reduce;
"""
    out += body_sk
    out += """    add.u32 %b, %b, 1;
    bra q4gemm_sk_loop;
q4gemm_sk_reduce:
    setp.eq.u32 %plane0, %lane, 0;
"""
    for k in range(TILE):
        out += f"""    // 8 contiguous 4-lane groups via down(1, 2), then sequential P0..P7 via idx.
    shfl.sync.down.b32 %other, %acc{k}, 1, 31, 0xffffffff;
    add.f32 %acc{k}, %acc{k}, %other;
    shfl.sync.down.b32 %other, %acc{k}, 2, 31, 0xffffffff;
    add.f32 %acc{k}, %acc{k}, %other;
    mov.f32 %sum, %acc{k};
"""
        for src_lane in (4, 8, 12, 16, 20, 24, 28):
            out += f"""    shfl.sync.idx.b32 %other, %acc{k}, {src_lane}, 31, 0xffffffff;
    add.f32 %sum, %sum, %other;
"""
        out += f"""    mov.u32 %u0, red;
    shl.b32 %u1, %warp, 2;
    add.u32 %u0, %u0, %u1;
    add.u32 %u0, %u0, {32 * k};
    @%plane0 st.shared.f32 [%u0], %sum;
"""
    out += """    bar.sync 0;
    setp.eq.u32 %pfirst, %part, 0;
    and.pred %p0, %plane0, %pfirst;
    and.pred %p0, %p0, %pvalid;
    @!%p0 bra q4gemm_sk_done;
    mul.wide.u32 %r64, %row, 4;
"""
    for k in range(TILE):
        out += f"""    @!%pv{k} bra q4gemm_sk_done;
    mov.u32 %u0, red;
    shl.b32 %u1, %warp, 2;
    add.u32 %u0, %u0, %u1;
    add.u32 %u0, %u0, {32 * k};
    ld.shared.f32 %sum, [%u0];
    mov.u32 %u2, 1;
q4gemm_sk_sum{k}:
    setp.ge.u32 %pin, %u2, %split;
    @%pin bra q4gemm_sk_store{k};
    add.u32 %u0, %u0, 4;
    ld.shared.f32 %other, [%u0];
    add.f32 %sum, %sum, %other;
    add.u32 %u2, %u2, 1;
    bra q4gemm_sk_sum{k};
q4gemm_sk_store{k}:
    add.u64 %addr, %yb{k}, %r64;
    st.global.f32 [%addr], %sum;
"""
    out += """q4gemm_sk_done:
    ret;
}
"""
    return out


def gen_q6gemm_sk(gemv_text: str) -> str:
    src = extract_entry(gemv_text, "q6gemm8")
    body = extract_between(
        src,
        "    mul.wide.u32 %addr, %b, 210;\n",
        "q6gemm8_next:\n",
    )
    assert body.count("q6gemm8_v") == 2 * TILE, "unexpected q6gemm8 vector label count"
    body_sk = body.replace("q6gemm8_v", "q6gemm_sk_v")
    assert body_sk.replace("q6gemm_sk_v", "q6gemm8_v") == body, "q6 body diverged"

    out = f"""
// Derived verbatim from gemv.ptx::q6gemm8 for Q6_K dequant and per-block lane dots.
// 128 threads = 4 warps = 8 half-warps, tile = {TILE} vectors, psplit in {{1, 2, 4, 8}}.
// Contiguous split-K segments [b_start, b_end) per half-warp + independent 16-lane
// half-warp reduction shfl.down(1, 2, 4, 8) + sequential half-warp reduction in shared
// memory. Deterministic, no atomicAdd.
.visible .entry q6gemm_sk(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 pcols,
    .param .u32 prows,
    .param .u32 psplit,
    .param .u32 pm
)
{{
    .shared .align 16 .f32 red[{8 * TILE}];
    .reg .pred %pvalid, %pin, %p0, %pt0, %pfirst, %pv<{TILE}>;
    .reg .b16 %h0, %h1;
    .reg .f32 %d, %t0, %t1, %t2, %t3, %other, %sum, %sx0;
    .reg .f32 %acc<{TILE}>, %x<16>, %qv<16>, %sq<4>;
    .reg .u32 %tix, %hw, %t, %split, %rpb, %row, %rows, %cols, %nblocks, %part;
    .reg .u32 %b, %bend, %u0, %u1, %u2, %w0, %w1, %w2, %n, %l, %is;
    .reg .u32 %mbase, %mcount, %col;
    .reg .s32 %s0, %s1, %s2, %s3, %sq_i;
    .reg .u64 %w, %x, %y, %rowbase, %base, %addr, %xaddr, %r64, %stride, %xb<{TILE}>, %yb<{TILE}>;

"""
    out += vector_prologue(TILE)
    out += """    mov.u32 %tix, %tid.x;
    shr.u32 %hw, %tix, 4;
    and.b32 %t, %tix, 15;
    mov.u32 %u0, 8;
    div.u32 %rpb, %u0, %split;
    div.u32 %row, %hw, %split;
    rem.u32 %part, %hw, %split;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, %rpb, %row;
    setp.lt.u32 %pvalid, %row, %rows;
    shr.u32 %nblocks, %cols, 8;
    mul.wide.u32 %stride, %nblocks, 210;
    cvt.u64.u32 %r64, %row;
    mul.lo.u64 %addr, %r64, %stride;
    add.u64 %rowbase, %w, %addr;
    // Contiguous split-K segment [b_start, b_end) for this half-warp.
    mul.lo.u32 %u0, %part, %nblocks;
    div.u32 %b, %u0, %split;
    add.u32 %u1, %part, 1;
    mul.lo.u32 %u0, %u1, %nblocks;
    div.u32 %bend, %u0, %split;
    // Lane mapping inside 256-element super-block (identical to q6gemm8).
    shr.u32 %n, %t, 3;
    and.b32 %l, %t, 7;
    shl.b32 %l, %l, 2;
    shr.u32 %is, %l, 4;
    @!%pvalid bra q6gemm_sk_reduce;
q6gemm_sk_loop:
    setp.ge.u32 %p0, %b, %bend;
    @%p0 bra q6gemm_sk_reduce;
"""
    out += body_sk
    out += """    add.u32 %b, %b, 1;
    bra q6gemm_sk_loop;
q6gemm_sk_reduce:
    setp.eq.u32 %pt0, %t, 0;
"""
    for k in range(TILE):
        out += f"""    // Independent 16-lane half-warp reduction via down(1, 2, 4, 8):
    // lane 0 reads only lanes 0..15; lane 16 reads only lanes 16..31.
    shfl.sync.down.b32 %other, %acc{k}, 1, 31, 0xffffffff;
    add.f32 %acc{k}, %acc{k}, %other;
    shfl.sync.down.b32 %other, %acc{k}, 2, 31, 0xffffffff;
    add.f32 %acc{k}, %acc{k}, %other;
    shfl.sync.down.b32 %other, %acc{k}, 4, 31, 0xffffffff;
    add.f32 %acc{k}, %acc{k}, %other;
    shfl.sync.down.b32 %other, %acc{k}, 8, 31, 0xffffffff;
    add.f32 %acc{k}, %acc{k}, %other;
    mov.u32 %u0, red;
    shl.b32 %u1, %hw, 2;
    add.u32 %u0, %u0, %u1;
    add.u32 %u0, %u0, {32 * k};
    @%pt0 st.shared.f32 [%u0], %acc{k};
"""
    out += """    bar.sync 0;
    setp.eq.u32 %pfirst, %part, 0;
    and.pred %p0, %pt0, %pfirst;
    and.pred %p0, %p0, %pvalid;
    @!%p0 bra q6gemm_sk_done;
    mul.wide.u32 %r64, %row, 4;
"""
    for k in range(TILE):
        out += f"""    @!%pv{k} bra q6gemm_sk_done;
    mov.u32 %u0, red;
    shl.b32 %u1, %hw, 2;
    add.u32 %u0, %u0, %u1;
    add.u32 %u0, %u0, {32 * k};
    ld.shared.f32 %sum, [%u0];
    mov.u32 %u2, 1;
q6gemm_sk_sum{k}:
    setp.ge.u32 %pin, %u2, %split;
    @%pin bra q6gemm_sk_store{k};
    add.u32 %u0, %u0, 4;
    ld.shared.f32 %other, [%u0];
    add.f32 %sum, %sum, %other;
    add.u32 %u2, %u2, 1;
    bra q6gemm_sk_sum{k};
q6gemm_sk_store{k}:
    add.u64 %addr, %yb{k}, %r64;
    st.global.f32 [%addr], %sum;
"""
    out += """q6gemm_sk_done:
    ret;
}
"""
    return out


SPECIAL_REGS = {
    "%tid.x", "%tid.y", "%tid.z",
    "%ctaid.x", "%ctaid.y", "%ctaid.z",
    "%ntid.x", "%ntid.y", "%ntid.z",
    "%nctaid.x", "%nctaid.y", "%nctaid.z",
}


def verify_ptx(text: str) -> None:
    """Static checks on generated PTX: ASCII, LF, declared regs/params/labels/shared, no MMA/F16/atom."""
    assert text.isascii(), "PTX must be pure ASCII"
    assert "\r" not in text, "PTX must use LF line endings"
    assert "mma." not in text, "FP32 control kernels must not use Tensor Core MMA"
    assert "atom." not in text, "FP32 control kernels must not use atomicAdd"
    assert "cvt.rn.f16" not in text, "FP32 control kernels must not convert activations/weights to FP16"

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
            if line.startswith(".shared "):
                continue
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
    expected = ["q4gemm_sk", "q6gemm_sk"]
    assert found == expected, f"unexpected entries: {found}"


def main() -> None:
    raw = GEMV_PTX.read_bytes()
    assert b"\r\n" not in raw, "gemv.ptx must use LF before generating PTX"
    gemv_text = raw.decode("ascii")
    header = (
        "// Generated by gen_hc_reord.py. Do not edit by hand.\n"
        "// Pure FP32 summation-order control kernels for batched HC prefill\n"
        "// (LLMK_GPU_HC_MMA=6 up+down, =7 up only, =8 up+down with S <= 4). Contiguous split-K + reordered\n"
        "// lane reduction; Q4_K / Q6_K dequant and block dots verbatim from gemv.ptx.\n"
    )
    output = header + gen_q4gemm_sk(gemv_text) + gen_q6gemm_sk(gemv_text)
    verify_ptx(output)
    OUT_PTX.write_bytes(output.encode("ascii"))
    print(f"wrote {OUT_PTX.name}: {len(output)} bytes, {output.count(chr(10))} lines")


if __name__ == "__main__":
    main()
