"""Bước 6: so logits của prefill tối ưu với prefill chính xác (từng token).

Dùng bởi `ref/prefill_check.ps1`. Đọc hai file `LLMK_LOGITS_DUMP` (f32 LE, `vocab` mỗi bước)
và hai chuỗi id; in top-1 trùng, max |Δlogit|, KL(p_chính_xác || p_tối_ưu) theo từng bước
tới bước đầu tiên greedy tách (sau đó hai bên không còn cùng đầu vào).
"""
import math
import struct
import sys


def load(path, vocab):
    data = open(path, "rb").read()
    if vocab <= 0 or not data or len(data) % (4 * vocab):
        raise ValueError(f"{path}: kích thước logits không hợp lệ")
    n = len(data) // 4
    vals = struct.unpack("<%df" % n, data)
    if not all(map(math.isfinite, vals)):
        raise ValueError(f"{path}: logits có NaN/Inf")
    return [vals[i * vocab:(i + 1) * vocab] for i in range(n // vocab)]


def main():
    exact_path, opt_path, vocab, ids_a, ids_b = sys.argv[1:6]
    vocab = int(vocab)
    ids_a = [int(x) for x in ids_a.split(",") if x]
    ids_b = [int(x) for x in ids_b.split(",") if x]
    ea = load(exact_path, vocab)
    eb = load(opt_path, vocab)
    if len(ea) != len(eb) or len(ids_a) < len(ea) or len(ids_b) < len(eb):
        raise ValueError("số bước hoặc ID không khớp")
    steps = len(ea)
    max_allowed_kl = float(sys.argv[6]) if len(sys.argv) > 6 else math.inf
    top1 = 0
    max_d = 0.0
    max_kl = 0.0
    peak_step = 1
    first_over = None
    used = 0
    for s in range(steps):
        a, b = ea[s], eb[s]
        ia = max(range(vocab), key=a.__getitem__)
        ib = max(range(vocab), key=b.__getitem__)
        top1 += ia == ib
        max_d = max(max_d, max(abs(x - y) for x, y in zip(a, b)))
        ma, mb = max(a), max(b)
        za = sum(math.exp(x - ma) for x in a)
        zb = sum(math.exp(y - mb) for y in b)
        kl = 0.0
        for x, y in zip(a, b):
            pa = math.exp(x - ma) / za
            if pa > 0.0:
                kl += pa * ((x - ma - math.log(za)) - (y - mb - math.log(zb)))
        if kl > max_kl:
            max_kl, peak_step = kl, s + 1
        if kl > max_allowed_kl and first_over is None:
            first_over = s + 1
        used += 1
        if ia != ib:
            break
    same = ids_a == ids_b
    first_id = next((i + 1 for i, (a, b) in enumerate(zip(ids_a, ids_b)) if a != b), None)
    print(f"steps={used} top1={top1}/{used} max_dlogit={max_d:.6g} max_kl={max_kl:.7g} "
          f"greedy_same={same} peak_step={peak_step} first_over={first_over} "
          f"first_id_diff={first_id} first_top1_diff={used if top1 != used else None}")
    sys.exit(0 if same and top1 == steps and max_kl <= max_allowed_kl else 1)


if __name__ == "__main__":
    main()
