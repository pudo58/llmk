"""Chạy một lượt `llmk` với biến môi trường cố định và lấy dump logits."""
import array
import hashlib
import os
import re
import subprocess as sp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ref/fixtures/gate"
STEPS = 32
LIMIT = 1200  # giây cho một lượt


def prompts():
    """{tên: (id của prompt, 32 id ép)}."""
    out = {}
    for line in (DATA / "prompts.txt").read_text(encoding="ascii").splitlines():
        if line.startswith("#"):
            continue
        name, rest = line.split(": ")
        prompt, forced = (list(map(int, part.split())) for part in rest.split(" / "))
        out[name] = (prompt, forced)
    return out


def clean_env(**extra):
    """Môi trường không còn `LLMK_*` của người chạy và cố định tiếng Việt, để kết quả không phụ thuộc máy đang đặt gì."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LLMK_")}
    env["LLMK_LANG"] = "vi"  # script đọc thông báo tiếng Việt
    env.update({f"LLMK_{k}": str(v) for k, v in extra.items()})
    return env


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


class Failed(Exception):
    """Lượt chạy hỏng, kèm phần cuối của log."""


class Runner:
    def __init__(self, exe, model, work):
        self.exe, self.model, self.work = Path(exe), Path(model), Path(work)

    def ids(self, name, ids):
        path = self.work / f"{name}.txt"
        path.write_text(" ".join(map(str, ids)), encoding="ascii")
        return path

    def logits(self, tag, prompt, steps, ram="24GiB", forced=None, command="bench", **env):
        """Dump logits `steps` bước vào `work/tag.bin`. Trả (đường dẫn, dòng tốc độ đọc)."""
        dump = self.work / f"{tag}.bin"
        dump.unlink(missing_ok=True)
        args = [self.exe, command, "--model", self.model, "--ids-file", self.ids(f"{tag}-prompt", prompt),
                "--ram", ram, "--ctx", 4352, "--max-new", steps, "--gpu"]
        if command == "bench":
            args.append("--json")
        if forced:
            args += ["--force-ids", self.ids(f"{tag}-forced", forced)]
        log = self.work / f"{tag}.log"
        with log.open("wb") as f:
            run = sp.run(list(map(str, args)), env=clean_env(LOGITS_DUMP=dump, **env), stdout=f,
                         stderr=sp.STDOUT, timeout=LIMIT)
        text = log.read_text(encoding="utf8", errors="replace")
        if run.returncode or not dump.exists():
            raise Failed(f"mã thoát {run.returncode}: {text[-400:].strip()}")
        speed = re.search(r"^prefill: .*\((.*)\)", text, re.M)
        return dump, speed.group(1) if speed else ""


def rows(path, steps):
    """Logits từng bước."""
    flat = array.array("f")
    flat.frombytes(Path(path).read_bytes())
    width = len(flat) // steps
    if not width or len(flat) != width * steps:
        raise Failed(f"{path}: {len(flat)} số, không chia đều cho {steps} bước")
    return [flat[i * width:(i + 1) * width] for i in range(steps)]
