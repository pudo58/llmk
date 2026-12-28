"""Tạo model `qwen3moe` trọng số ngẫu nhiên, đúng kích thước lớp của Qwen3-30B-A3B, để so llmk với
llama.cpp khi không có file thật. Vocab chép từ một GGUF có sẵn.
Dùng: python make_qwen3.py VOCAB_GGUF DST [layers]"""
import sys, numpy as np, ggufio

src, dst = sys.argv[1], sys.argv[2]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 3
H, NQ, NKV, HEAD, E, K, FFN = 2048, 32, 4, 128, 128, 8, 768
F32, Q4_K, Q6_K = 0, 12, 14
rng = np.random.default_rng(1)
g = ggufio.read(src)
vocab = len(next(v for k, _, v in g['kv'] if k == 'tokenizer.ggml.tokens')[1])
g['f'].close()

U32, FLT, STR = 4, 6, 8
A = 'qwen3moe.'
kv = [('general.architecture', STR, 'qwen3moe'), ('general.name', STR, 'qwen3moe-ngau-nhien'),
      (A + 'block_count', U32, L), (A + 'context_length', U32, 40960), (A + 'embedding_length', U32, H),
      (A + 'feed_forward_length', U32, 6144), (A + 'attention.head_count', U32, NQ),
      (A + 'attention.head_count_kv', U32, NKV), (A + 'rope.freq_base', FLT, 1e6),
      (A + 'attention.layer_norm_rms_epsilon', FLT, 1e-6), (A + 'expert_used_count', U32, K),
      (A + 'attention.key_length', U32, HEAD), (A + 'attention.value_length', U32, HEAD),
      (A + 'expert_count', U32, E), (A + 'expert_feed_forward_length', U32, FFN)]
for k, t, v in g['kv']:
    if k == 'tokenizer.ggml.pre': v = 'qwen2'
    if k.startswith('tokenizer.') and k != 'tokenizer.chat_template': kv.append((k, t, v))


def blocks(ty, n, std):
    """`n` khối lượng tử có giá trị trung bình 0, độ lệch chuẩn `std`."""
    d = np.float16(std / 148)
    if ty == Q4_K:
        out = rng.integers(0, 256, (n, 144), np.uint8)
        # 8 scale và 8 min 6 bit, đều bằng 32: x = 32·d·(q − 7,5).
        out[:, 4:16] = np.frombuffer(pack_scales([32] * 8, [32] * 8), np.uint8)
        out[:, :2] = np.frombuffer(d.tobytes(), np.uint8)
        out[:, 2:4] = np.frombuffer(np.float16(7.5 * d).tobytes(), np.uint8)
        return out.tobytes()
    out = rng.integers(0, 256, (n, 210), np.uint8)
    out[:, 192:208] = 8
    out[:, 208:210] = np.frombuffer(d.tobytes(), np.uint8)
    return out.tobytes()


def pack_scales(ls, lm):
    b = [0] * 12
    for j in range(4):
        b[j] = ls[j] | (ls[j + 4] >> 4) << 6
        b[j + 4] = lm[j] | (lm[j + 4] >> 4) << 6
        b[j + 8] = (ls[j + 4] & 15) | (lm[j + 4] & 15) << 4
    return bytes(b)


out = []


def mat(name, dims, ty, std):
    n = int(np.prod(dims)) // 256
    size = {Q4_K: 144, Q6_K: 210}[ty]

    def gen():
        left = n
        while left:
            m = min(left, 1 << 16); left -= m; yield blocks(ty, m, std)
    out.append((name, list(dims), ty, n * size, gen()))


def vec(name, n):
    v = (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    out.append((name, [n], F32, 4 * n, iter([v.tobytes()])))


W = H ** -0.5
mat('token_embd.weight', (H, vocab), Q4_K, 1.0)
vec('output_norm.weight', H)
mat('output.weight', (H, vocab), Q6_K, 2 * W)
for i in range(L):
    p = 'blk.%d.' % i
    vec(p + 'attn_norm.weight', H); vec(p + 'ffn_norm.weight', H)
    mat(p + 'attn_q.weight', (H, NQ * HEAD), Q4_K, W); vec(p + 'attn_q_norm.weight', HEAD)
    mat(p + 'attn_k.weight', (H, NKV * HEAD), Q4_K, W); vec(p + 'attn_k_norm.weight', HEAD)
    mat(p + 'attn_v.weight', (H, NKV * HEAD), Q6_K, W)
    mat(p + 'attn_output.weight', (NQ * HEAD, H), Q4_K, 2 * W)
    mat(p + 'ffn_gate_inp.weight', (H, E), Q4_K, 2 * W)
    mat(p + 'ffn_gate_exps.weight', (H, FFN, E), Q4_K, 2 * W)
    mat(p + 'ffn_up_exps.weight', (H, FFN, E), Q4_K, 2 * W)
    mat(p + 'ffn_down_exps.weight', (FFN, H, E), Q6_K if i % 2 else Q4_K, 2 * W)
ggufio.write(dst, kv, out)
print('ok', len(out), 'tensor, vocab', vocab)
