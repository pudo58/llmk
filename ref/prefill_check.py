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
    n = len(data) // 4
    vals = struct.unpack("<%df" % n, data)
    return [vals[i * vocab:(i + 1) * vocab] for i in range(n // vocab)]


def main():
    exact_path, opt_path, vocab, ids_a, ids_b = sys.argv[1:6]
    vocab = int(vocab)
    ids_a = [int(x) for x in ids_a.split(",") if x]
    ids_b = [int(x) for x in ids_b.split(",") if x]
    ea = load(exact_path, vocab)
    eb = load(opt_path, vocab)
    steps = min(len(ea), len(eb))
    top1 = 0
    max_d = 0.0
    max_kl = 0.0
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
        max_kl = max(max_kl, kl)
        used += 1
        if ia != ib:
            break
    same = ids_a == ids_b
    print("steps=%d top1=%d/%d max_dlogit=%.6g max_kl=%.3g greedy_same=%s" % (
        used, top1, used, max_d, max_kl, same))
    sys.exit(0 if same and top1 == used else 1)


if __name__ == "__main__":
    main()
