"""Measure direct reads for Qwen3-Next routed experts using one temporary file.

Python 3.9+ on Windows or Linux. No model weights, third-party packages or admin
rights required. The file system must support unbuffered/direct reads.
"""

import ctypes
import mmap
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path


MIB = 1024 * 1024
BLOCK = 3 * 2048 * 512 // 32 * 18  # gate/up/down; each 32-weight Q4 block has an FP16 scale.
BLOCKS = 64
LAYERS = 48
TOP_K = 10
RESERVE = 256 * MIB


@contextmanager
def open_reader(path):
    # mmap returns a page-aligned buffer. Each worker has its own handle and cursor.
    with mmap.mmap(-1, BLOCK) as buffer:
        if sys.platform.startswith("linux"):
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            try:
                yield lambda offset: os.preadv(fd, [buffer], offset)
            finally:
                os.close(fd)
        elif os.name == "nt":
            from ctypes import wintypes as wt
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            create = kernel.CreateFileW
            create.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE]
            create.restype = wt.HANDLE
            seek = kernel.SetFilePointerEx
            seek.argtypes = [wt.HANDLE, ctypes.c_longlong, wt.LPVOID, wt.DWORD]
            read = kernel.ReadFile
            read.argtypes = [wt.HANDLE, wt.LPVOID, wt.DWORD, ctypes.POINTER(wt.DWORD), wt.LPVOID]
            close = kernel.CloseHandle
            close.argtypes = [wt.HANDLE]
            handle = create(str(path), 0x80000000, 1, None, 3, 0x20000000, None)
            if handle == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            addr = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
            count = wt.DWORD()

            def read_at(offset):
                if not seek(handle, offset, None, 0):
                    raise ctypes.WinError(ctypes.get_last_error())
                if not read(handle, addr, BLOCK, ctypes.byref(count), None):
                    raise ctypes.WinError(ctypes.get_last_error())
                return count.value

            try:
                yield read_at
            finally:
                close(handle)
        else:
            raise OSError("This probe supports Windows and Linux only.")


def read_chunk(reader, indices):
    for index in indices:
        if reader(index * BLOCK) != BLOCK:
            raise OSError("Short direct read")


def trial(path, trace, workers):
    with ExitStack() as resources:
        readers = [resources.enter_context(open_reader(path)) for _ in range(workers)]
        pool = resources.enter_context(ThreadPoolExecutor(max_workers=workers))
        starts = time.perf_counter()
        for indices in trace:
            pending = [pool.submit(read_chunk, reader, indices[i::workers]) for i, reader in enumerate(readers)]
            for future in pending:
                future.result()  # Next layer begins after all ten expert reads.
        return time.perf_counter() - starts


def main():
    directory = Path(tempfile.gettempdir())
    size = BLOCK * BLOCKS
    free = shutil.disk_usage(directory).free
    print(f"Temp volume {directory.anchor} | free={free / MIB:.1f} MiB | file={size / MIB:g} MiB")
    if free < size + RESERVE:
        raise SystemExit("Insufficient free space for fixture plus 256 MiB reserve.")
    rnd = random.Random(20261127)
    trace = [rnd.sample(range(BLOCKS), TOP_K) for _ in range(LAYERS)]
    amount = BLOCK * LAYERS * TOP_K / MIB
    samples = {1: [], 4: []}
    with tempfile.TemporaryDirectory(prefix="expert-direct-") as folder:
        path = Path(folder) / "blocks.bin"
        with path.open("xb") as target:
            for _ in range(BLOCKS):
                if shutil.disk_usage(directory).free < RESERVE + BLOCK:
                    raise SystemExit("Available space fell below reserve during setup.")
                target.write(os.urandom(BLOCK))
            target.flush()
            os.fsync(target.fileno())
        for workers in (1, 4, 4, 1, 1, 4):
            elapsed = trial(path, trace, workers)
            samples[workers].append(elapsed)
            print(f"{workers} workers | {amount:g} MiB / {elapsed:.4f} s = {amount/elapsed:.1f} MiB/s")
    for workers, times in samples.items():
        median = statistics.median(times)
        print(f"Median, {workers} workers: {amount/median:.1f} MiB/s; {median*1000/LAYERS:.2f} ms per group of {TOP_K}")


if __name__ == "__main__":
    main()
