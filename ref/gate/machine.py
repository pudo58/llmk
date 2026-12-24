"""Máy và file model của lượt kiểm, và khoá để không có hai lượt cùng dùng card."""
import contextlib
import hashlib
import os
import platform
import subprocess as sp
import tempfile
from pathlib import Path


def text(*args):
    try:
        return sp.run(args, capture_output=True, text=True, encoding="utf8", errors="replace").stdout.strip()
    except OSError:
        return ""


def cpu():
    if os.name == "nt":
        import winreg
        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return " ".join(winreg.QueryValueEx(key, "ProcessorNameString")[0].split())
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return " ".join(line.split(":", 1)[1].split())
    return platform.processor() or platform.machine()


def name():
    """Card và CPU. Expert trượt card tính trên CPU, nên cả hai đều có thể làm đổi số lẻ cuối."""
    card = text("nvidia-smi", "--query-gpu=name", "--format=csv,noheader").splitlines()
    return f"{card[0] if card else 'không có card'} + {cpu()}"


def stamp(model):
    """Dấu của file model: cỡ, và mã của 1 MiB đầu cùng 1 MiB cuối."""
    size = os.path.getsize(model)
    with open(model, "rb") as f:
        digest = hashlib.sha256(f.read(1 << 20))
        f.seek(max(0, size - (1 << 20)))
        digest.update(f.read())
    return {"bytes": size, "sum": digest.hexdigest()}


def alive(pid):
    if os.name == "nt":
        return f'"{pid}"' in text("tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH")
    return Path(f"/proc/{pid}").exists()


def others():
    """Các tiến trình llmk khác: chúng giữ VRAM nên lượt kiểm sẽ thiếu chỗ."""
    if os.name == "nt":
        rows = text("tasklist", "/FO", "CSV", "/NH").splitlines()
        return [row.split('","')[1] for row in rows if row.lower().startswith('"llmk')]
    return text("pgrep", "-x", "llmk").split()


@contextlib.contextmanager
def lock():
    path = Path(tempfile.gettempdir()) / "llmk-check.lock"
    while True:
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            pid = path.read_text().strip()
            if pid.isdigit() and alive(int(pid)):
                raise SystemExit(f"một lượt kiểm khác đang chạy (tiến trình {pid})") from None
            path.unlink(missing_ok=True)
    os.write(handle, str(os.getpid()).encode())
    os.close(handle)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)
