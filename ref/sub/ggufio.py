"""Đọc/ghi GGUF tối thiểu: metadata, bảng tensor, dữ liệu theo offset."""
import struct

T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}

def _rs(f):
    n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf-8')

def _rv(f, t):
    if t in T:
        fmt = '<' + T[t]; return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if t == 8: return _rs(f)
    if t == 9:
        et, n = struct.unpack('<IQ', f.read(12)); return (et, [_rv(f, et) for _ in range(n)])
    raise ValueError(t)

def read(path):
    f = open(path, 'rb')
    magic, ver, nt, nkv = struct.unpack('<4sIQQ', f.read(24)); assert magic == b'GGUF', magic
    kv = []
    for _ in range(nkv):
        k = _rs(f); t, = struct.unpack('<I', f.read(4)); kv.append((k, t, _rv(f, t)))
    tensors = []
    for _ in range(nt):
        name = _rs(f); nd, = struct.unpack('<I', f.read(4))
        dims = list(struct.unpack('<%dQ' % nd, f.read(8 * nd)))
        ty, off = struct.unpack('<IQ', f.read(12)); tensors.append([name, dims, ty, off])
    align = next((v for k, t, v in kv if k == 'general.alignment'), 32)
    base = (f.tell() + align - 1) // align * align
    return dict(f=f, ver=ver, kv=kv, tensors=tensors, align=align, base=base)

def _ws(f, s):
    b = s.encode('utf-8'); f.write(struct.pack('<Q', len(b))); f.write(b)

def _wv(f, t, v):
    if t in T: f.write(struct.pack('<' + T[t], v))
    elif t == 8: _ws(f, v)
    elif t == 9:
        et, items = v; f.write(struct.pack('<IQ', et, len(items)))
        for x in items: _wv(f, et, x)
    else: raise ValueError(t)

def write(path, kv, tensors, align=32):
    """tensors: list (name, dims, ty, nbytes, chunks) với chunks là iterator bytes."""
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), len(kv)))
        for k, t, v in kv:
            _ws(f, k); f.write(struct.pack('<I', t)); _wv(f, t, v)
        off = 0; offs = []
        for name, dims, ty, nb, _ in tensors:
            offs.append(off); off = (off + nb + align - 1) // align * align
        for (name, dims, ty, nb, _), o in zip(tensors, offs):
            _ws(f, name); f.write(struct.pack('<I', len(dims))); f.write(struct.pack('<%dQ' % len(dims), *dims))
            f.write(struct.pack('<IQ', ty, o))
        f.write(b'\0' * ((-f.tell()) % align))
        for (name, dims, ty, nb, chunks), o in zip(tensors, offs):
            n = 0
            for c in chunks: f.write(c); n += len(c)
            assert n == nb, (name, n, nb)
            f.write(b'\0' * ((-nb) % align))
