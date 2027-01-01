"""Các nhóm kiểm. Mỗi hàm trả danh sách lỗi; rỗng là đạt."""
import re
import shutil
import subprocess as sp
import sys
import time

from . import score
from .run import DATA, ROOT, STEPS, Failed, clean_env, prompts, sha

GPU = ROOT / "crates/llmk-decoder/src/gpu"

# Như lúc lấy mã chuẩn: số ô expert cố định, không để VRAM trống quyết định expert nào nằm trên card.
PROMPT_ENV = dict(GPU_EXPERT_CAP=2048, PROFILE=1, GPU_PIN_RAM=20, GPU_HC_MMA=6)
CONFIG_ENV = dict(GPU_HC_MMA=0, GPU_FLOW=1, GPU_G4=1)
CONFIG_STEPS = 8
# tên: (prompt, RAM, số ô expert, biến thêm). Mỗi cấu hình còn chạy lại với RAM ghim.
CONFIGS = {
    "docs": ("docs", "24GiB", 2048, {}),
    "sparse": ("rep", "24GiB", 2048, {}),
    "dense": ("d0", "24GiB", 2048, {}),
    "lru": ("docs", "8GiB", 2048, {}),
    "cap128": ("docs", "24GiB", 128, {}),
    "cap300": ("docs", "24GiB", 300, {}),
    "tail128": ("docs", "24GiB", 2048, {"PREFILL_TAIL": 128}),
}
LONG = dict(TEST_GPU=1, LONG_CTX=1, GPU_INSERT=0, PREFILL_WARM=0)
STALL = dict(TEST_GPU=1, RELAY_STALL=5, GPU_INSERT=0, PREFILL_GPU=0, PREFILL_WARM=0)
# (tên, biến, tham số cargo test, số test phải chạy)
CHAT = [
    ("nhiều lượt đặt lại", dict(TEST_GPU=1), ["--test", "reset", "reset_cycles_keep"], 1),
    ("đặt lại, tất định", dict(TEST_GPU=1, DETERMINISTIC=1), ["--test", "reset", "reset_qwen_gpu"], 1),
    ("nối tiếp hội thoại", dict(TEST_GPU=1), ["--lib", "resumed_turns_match"], 1),
    ("chuỗi dài, trùng bit", LONG, ["--lib", "decode::resume_tests"], 6),
    ("đổi sang chuỗi dài giữa chừng", dict(TEST_GPU=1, LONG_CTX=2040), ["--lib", "resumed_turns_cross"], 1),
    ("CPU nghẽn giữa câu trả lời", STALL, ["--lib", "a_stalled_answer"], 1),
    ("lô đoán, shared khác kiểu nén", dict(TEST_GPU=1), ["--lib", "mixed_shared_type"], 1),
    ("nối tiếp ngắn theo lô, trùng bit", dict(TEST_GPU=1, GPU_INSERT=0, PREFILL_GPU=0, PREFILL_WARM=0),
     ["--lib", "a_short_follow_up"], 1),
]


def say(mark, what, since, note=""):
    print(f"  {mark:5} {what:34} {time.monotonic() - since:6.1f} giây  {note}", flush=True)


def command(what, args, wrong, **env):
    """Chạy một lệnh ở gốc repo; hỏng thì in phần cuối đầu ra."""
    since = time.monotonic()
    run = sp.run(args, cwd=ROOT, env=clean_env(**env), stdout=sp.PIPE, stderr=sp.STDOUT, text=True,
                 encoding="utf8", errors="replace")
    say("HỎNG" if run.returncode else "đạt", what, since)
    if run.returncode:
        print(run.stdout[-3000:])
        wrong.append(what)
    return run.stdout


def tests(what, args, least, wrong, **env):
    """`cargo test`; ít hơn `least` test chạy thật cũng là hỏng, để bộ lọc sai tên không qua lọt."""
    since = time.monotonic()
    run = sp.run(["cargo", "test", "--release", *args], cwd=ROOT, env=clean_env(**env), stdout=sp.PIPE,
                 stderr=sp.STDOUT, text=True, encoding="utf8", errors="replace")
    counts = re.findall(r"^test result: \w+\. (\d+) passed; (\d+) failed", run.stdout, re.M)
    passed, failed = (sum(int(row[i]) for row in counts) for i in (0, 1))
    good = run.returncode == 0 and failed == 0 and passed >= least
    say("đạt" if good else "HỎNG", what, since, f"{passed} qua, {failed} hỏng")
    if not good:
        print("\n".join(re.findall(r"^.*(?:FAILED|panicked|error).*$", run.stdout, re.M)[:20]))
        wrong.append(what)


def code(_):
    wrong = []
    command("định dạng", ["cargo", "fmt", "--all", "--check"], wrong)
    command("giới hạn của repo", [sys.executable, "-X", "utf8", "ref/limits.py"], wrong)
    command("thông báo có đủ hai thứ tiếng", [sys.executable, "-X", "utf8", "ref/lang_check.py"], wrong)
    since = time.monotonic()
    moved = generated()
    say("HỎNG" if moved else "đạt", "PTX khớp script sinh", since, " ".join(moved))
    wrong += moved
    command("clippy", ["cargo", "clippy", "--workspace", "--all-targets", "--release", "--", "-D", "warnings"],
            wrong)
    target = "aarch64-unknown-linux-gnu"
    installed = sp.run(["rustup", "target", "list", "--installed"], capture_output=True, text=True).stdout \
        if shutil.which("rustup") else ""
    if target in installed:
        command("biên dịch cho ARM", ["cargo", "check", "--workspace", "--target", target], wrong)
    else:
        print(f"  bỏ    biên dịch cho ARM: chưa cài target {target}")
    return wrong


def generated():
    """File `.ptx` khác với đầu ra của script sinh nó. Luôn trả file về như trước.

    Xoá trắng mọi file trước khi sinh, nên file hay kernel không có script cũng bị bắt."""
    before = {path: path.read_bytes() for path in GPU.glob("*.ptx")}
    try:
        for path in before:
            path.write_bytes(b"")
        broken = [script.name for script in sorted(GPU.glob("gen_*.py"))
                  if sp.run([sys.executable, "-X", "utf8", script.name], cwd=GPU, stdout=sp.DEVNULL).returncode]
        return broken + [path.name for path, old in before.items() if path.read_bytes() != old]
    finally:
        for path, old in before.items():
            path.write_bytes(old)


def unit(_):
    wrong = []
    tests("mọi test, kể cả kernel trên card", ["--workspace"], 400, wrong, TEST_GPU=1)
    return wrong


def chat(run):
    wrong = []
    for what, env, args, least in CHAT:
        args = ["-p", "llmk-decoder", *args, "--", "--ignored", "--test-threads=1"]
        tests(what, args, least, wrong, GGUF=run.new.model, **env)
    return wrong


def compare(run, group, name, prompt, steps, base=None, **how):
    """Chạy một cấu hình và so mã băm logits với bản chuẩn hoặc với binary cũ. Trả lý do lệch."""
    since = time.monotonic()
    what = f"{group}/{name}"
    old = None
    try:
        dump, speed = run.new.logits(name, prompt, steps, **how)
        got = sha(dump)
        if run.old:
            old, _ = run.old.logits(name, prompt, steps, **how)
            want = sha(old)
        else:
            want = run.known.setdefault(base or group, {}).get(name)
    except (Failed, sp.TimeoutExpired) as err:
        say("HỎNG", what, since, str(err))
        return [what]
    if run.save:
        run.known[group][name] = got
        dump.unlink()
        say("ghi", what, since, speed)
        return []
    if got == want:
        dump.unlink()
        if old:
            old.unlink()
        say("trùng", what, since, speed)
        return []
    note = score.summary(old, dump, steps) if old else f"mã {got[:16]}, chuẩn {(want or 'chưa có')[:16]}"
    say("KHÁC", what, since, note)
    return [what]


def forced(run, group, base=None, **how):
    wrong = []
    for name, (prompt, ids) in run.pick(prompts()):
        wrong += compare(run, group, name, prompt, STEPS, base, forced=ids, **PROMPT_ENV, **how)
    return wrong


def texts(run):
    return forced(run, "prompts", GPU_G4=1)


def loading(run):
    """`run` bắt đầu đọc khi model còn đang nạp vào RAM; kết quả phải như khi đã nạp xong."""
    return forced(run, "loading", base="prompts", command="run")


def configs(run):
    texts = {name: ids for name, (ids, _) in prompts().items()}
    dense = (DATA.parent / "d0/vi.txt").read_text(encoding="ascii")
    texts["d0"] = list(map(int, dense.split()))
    wrong = []
    for name, (text, ram, cap, more) in run.pick(CONFIGS):
        for tag, pin in ((name, {}), (f"{name}-pin", {"GPU_PIN_RAM": 20})):
            env = CONFIG_ENV | {"GPU_EXPERT_CAP": cap} | more | pin
            wrong += compare(run, "configs", tag, texts[text], CONFIG_STEPS, ram=ram, **env)
    return wrong


def exact(run, name, prompt, want):
    """Bản FP32 đi từng token, sinh lại khi chưa có. Phải đúng mã đã khoá thì mới được dùng làm chuẩn."""
    run.store.mkdir(parents=True, exist_ok=True)
    kept = run.store / f"{name}.bin"
    if not kept.exists() or sha(kept) != want:
        env = dict(ACT_F32=1, PREFILL_BATCH=1, GPU_FLOW=0, GPU_EXPERT_CAP=2048)
        made, _ = run.new.logits(f"{name}-fp32", prompt, STEPS, **env)
        shutil.move(made, kept)
        if sha(kept) != want:
            raise Failed("bản FP32 không còn trùng bản đã khoá: đường tính chính xác đã đổi")
    return kept


def kl(run):
    """Cổng cho thay đổi cố ý làm đổi số lẻ, xem `score.py`. Chấm chung cả 12 đoạn."""
    wrong, seen, known = [], {}, score.controls()
    for name, (prompt, ids) in run.pick(prompts()):
        since = time.monotonic()
        try:
            ref = exact(run, name, prompt, known[name]["ref"])
            dump, _ = run.new.logits(name, prompt, STEPS, forced=ids, GPU_G4=1, **PROMPT_ENV)
            steps, right, got = score.compare(ref, dump, STEPS)
            dump.unlink()
        except (Failed, sp.TimeoutExpired) as err:
            say("HỎNG", f"kl/{name}", since, str(err))
            wrong.append(f"kl/{name}")
            continue
        seen[name] = steps, [a == b for a, b in zip(right, got)]
        note = f"KL trung bình {sum(steps) / STEPS:.2e}, token đứng đầu đúng {sum(seen[name][1])}/{STEPS}"
        say("đo", f"kl/{name}", since, note)
    if len(seen) < len(known):
        print("  chưa đủ 12 đoạn nên không kết luận")
        return wrong
    for what, mark, most in score.judge(seen):
        print(f"  {'đạt' if mark <= most else 'HỎNG':5} {what:34} {mark:6.2f}, cho phép {most}")
        if mark > most:
            wrong.append(what)
    return wrong


GROUPS = {
    "code": (code, "định dạng, giới hạn của repo, thông báo hai thứ tiếng, PTX, clippy, ARM"),
    "unit": (unit, "cargo test, có kernel trên card"),
    "chat": (chat, "giữ, lùi, lưu và xen kẽ hội thoại trên model thật"),
    "prompts": (texts, "12 đoạn văn, 32 bước ép token, logits trùng từng byte"),
    "loading": (loading, "như prompts, chạy khi model còn đang nạp"),
    "configs": (configs, "14 cấu hình RAM, VRAM và ghim, logits trùng từng byte"),
    "kl": (kl, "độ lệch so với FP32, cho thay đổi cố ý làm đổi số lẻ"),
}
# Dùng file `llmk` đã dựng, không chỉ mã nguồn.
NEEDS_EXE = {"prompts", "loading", "configs", "kl"}
NEEDS_CARD = NEEDS_EXE | {"unit", "chat"}
