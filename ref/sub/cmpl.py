"""So hai dump logits (f32, V mỗi hàng): top-1, KL(a||b), max|Δ| từng hàng."""
import sys, numpy as np
V = 248320
a = np.fromfile(sys.argv[1], np.float32).reshape(-1, V).astype(np.float64)
b = np.fromfile(sys.argv[2], np.float32).reshape(-1, V).astype(np.float64)
def lsm(x): m = x.max(1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
la, lb = lsm(a), lsm(b)
kl = (np.exp(la) * (la - lb)).sum(1)
t1 = (a.argmax(1) == b.argmax(1))
print('rows', len(a), 'top1', ''.join('=' if x else 'x' for x in t1), 'kl0 %.2e klmax %.2e maxd0 %.3f' % (kl[0], kl.max(), np.abs(a[0] - b[0]).max()))
