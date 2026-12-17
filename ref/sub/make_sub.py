"""Tạo model thử từ Qwen3.6: giữ `layers` lớp đầu, `experts` expert đầu, chọn `k`.
Dùng: python make_sub.py SRC DST layers experts k"""
import sys, ggufio
src, dst, L, E, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
g = ggufio.read(src); f = g['f']; A = g['arch'] if 'arch' in g else 'qwen35moe'
kv = []
for k, t, v in g['kv']:
    if k == A + '.block_count': v = L
    elif k == A + '.expert_count': v = E
    elif k == A + '.expert_used_count': v = K
    elif k == A + '.attention.recurrent_layers': v = (v[0], v[1][:L])
    elif k == 'general.name': v = v + '-sub%dx%d-k%d' % (L, E, K)
    kv.append((k, t, v))
starts = sorted(o for _, _, _, o in g['tensors'])
end_of = {}
import os
total = os.path.getsize(src) - g['base']
for i, o in enumerate(starts): end_of[o] = starts[i + 1] if i + 1 < len(starts) else total
out = []
def reader(off, nb):
    def gen():
        f.seek(g['base'] + off); left = nb
        while left:
            c = f.read(min(left, 1 << 24)); left -= len(c); yield c
    return gen()
from functools import reduce
BS = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 14: (256, 210), 13: (256, 176)}
def nbytes(dims, ty):
    n = reduce(lambda a, b: a * b, dims, 1); be, bb = BS[ty]; assert n % be == 0; return n // be * bb
for name, dims, ty, off in g['tensors']:
    if name.startswith('blk.'):
        if int(name.split('.')[1]) >= L: continue
    nb = nbytes(dims, ty)
    assert nb <= end_of[off] - off, name
    if name.endswith('_exps.weight') or name.endswith('ffn_gate_inp.weight'):
        assert dims[-1] == 256, (name, dims)
        dims = dims[:-1] + [E]; nb = nbytes(dims, ty)
    out.append((name, dims, ty, nb, reader(off, nb)))
ggufio.write(dst, kv, out, g['align'])
print('ok', len(out), 'tensors', os.path.getsize(dst) >> 20, 'MiB')
