"""So hai binary hoặc hai mức G1–G4, kiểm từng ID. Cài psutil để ghi tải CPU/RAM."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import statistics
import math
import subprocess
import time

try:
    import psutil
except ImportError:
    psutil = None


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_info():
    info = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if psutil:
        info["ram_free"] = psutil.virtual_memory().available
        info["cpu_pct"] = psutil.cpu_percent(interval=0.2)
        info["ffmpeg"] = [p.pid for p in psutil.process_iter(["name"])
                          if (p.info["name"] or "").lower().startswith("ffmpeg")]
    try:
        info["gpu"] = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.free,utilization.gpu",
            "--format=csv,noheader"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


def parse(text, n):
    ids = next(json.loads(s)["token_ids"] for s in text.splitlines()
               if s.startswith('{"token_ids":'))
    timing = re.search(r"^generate: (\d+) .*?\(([\d.]+) token/s\)", text, re.M)
    if not timing or int(timing[1]) != n or len(ids) <= n:
        raise ValueError("Thiếu token sinh hoặc số đo tốc độ")
    rows = [dict(re.findall(r"(\w+)=([\d.]+)", s)) for s in text.splitlines()
            if s.startswith("LLMK_PROFILE ple_ms=")]
    speed = float(timing[2])
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("Tốc độ không hợp lệ")
    return ids, speed, rows[-n:]


def metrics(rows):
    def mean(key):
        return statistics.mean(float(r[key]) for r in rows)
    fetched = sum(int(r.get("g1_pf", 0)) for r in rows)
    hits = sum(int(r.get("g1_hit", 0)) for r in rows)
    return (f"resident={mean('gpu_resident'):.0f} CPU/token={mean('moe_cpu_n'):.2f} "
            f"copies/token={mean('gpu_miss'):.2f} prefetch_hits={hits}/{fetched}")


def bench(args, mode, pair, i):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLMK_")}
    if not args.candidate:
        env["LLMK_GPU_" + args.stage] = str(mode)
    if args.cap:
        env["LLMK_GPU_EXPERT_CAP"] = str(args.cap)
    # Script xoá mọi LLMK_* của shell, nên đường ghim RAM và đuôi từng token phải truyền ở đây.
    if args.pin_ram is not None:
        env["LLMK_GPU_PIN_RAM"] = str(args.pin_ram)
    if args.tail is not None:
        env["LLMK_PREFILL_TAIL"] = str(args.tail)
    if args.profile:
        env["LLMK_PROFILE"] = "1"
    exe = args.candidate if args.candidate and i else args.exe
    if args.out_dir:
        path = args.out_dir / f"{pair + 1}-{'AB'[i]}"
        if args.logits:
            env["LLMK_LOGITS_DUMP"] = str(path.with_suffix(".bin").resolve())
        meta = {"before": load_info(), "cpu": platform.processor(), "binary_sha256": sha(exe),
                "ids_sha256": sha(args.ids), "model_bytes": args.model.stat().st_size,
                "env": {k: v for k, v in env.items() if k.startswith("LLMK_")}}
    cmd = [exe, "bench", "--model", args.model, "--ids-file", args.ids,
           "--json", "--ram", args.ram, "--ctx", str(args.ctx),
           "--max-new", str(args.tokens)]
    if not args.cpu:
        cmd.append("--gpu")
    started = time.monotonic()
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as run:
        while True:
            try:
                output, _ = run.communicate(timeout=1 if args.out_dir and psutil else None)
                break
            except subprocess.TimeoutExpired:
                free = psutil.virtual_memory().available
                meta["ram_free_min"] = min(meta.get("ram_free_min", free), free)
    if args.out_dir:
        meta.update(wall_s=time.monotonic() - started, exit=run.returncode,
                    cmd=list(map(str, cmd)), after=load_info())
        path.with_suffix(".log").write_text(output, encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if run.returncode:
        raise RuntimeError(output[-800:])
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", type=Path)
    source.add_argument("--logs", nargs=2, type=Path, metavar=("BASE", "OPT"))
    ap.add_argument("--exe", type=Path, default=Path("target/release/llmk.exe"))
    ap.add_argument("--candidate", type=Path, help="Binary B, cùng cấu hình mặc định với --exe")
    ap.add_argument("--cpu", action="store_true", help="So hai binary trên CPU")
    ap.add_argument("--out-dir", type=Path, help="Thư mục mới để lưu log và môi trường")
    ap.add_argument("--logits", action="store_true", help="Kiểm từng byte, không dùng đo tốc độ")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--ram", default="24GiB")
    ap.add_argument("--ctx", type=int, default=4352)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--cap", type=int)
    ap.add_argument("--pin-ram", type=int, help="LLMK_GPU_PIN_RAM (GiB) cho cả hai bên")
    ap.add_argument("--tail", type=int, help="LLMK_PREFILL_TAIL cho cả hai bên")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--stage", choices=("G1", "G2", "G3", "G4"))
    ap.add_argument("--mode", type=int, choices=(1, 2, 3))
    ap.add_argument("--pairs", type=int, default=1)
    args = ap.parse_args()
    if args.candidate and (args.stage or args.mode or args.logs):
        ap.error("--candidate cần --ids và không đổi stage/mode")
    if args.cpu and (not args.candidate or args.cap is not None or args.profile):
        ap.error("--cpu cần --candidate và không dùng --cap hoặc --profile")
    if args.logits and not (args.candidate and args.out_dir and (args.cpu or args.cap)):
        ap.error("--logits cần --candidate, --out-dir và --cap khi dùng GPU")
    if args.logs and args.out_dir:
        ap.error("--out-dir chỉ dùng khi chạy bench")
    if not args.candidate and not args.logs:
        args.stage = args.stage or "G1"
    if args.mode is None and args.stage:
        args.mode = {"G1": 1, "G2": 2, "G3": 3, "G4": 2}[args.stage]
    if args.mode == 3 and args.stage != "G3":
        ap.error("Mức 3 chỉ dùng với G3")
    if args.stage == "G4" and args.profile:
        ap.error("G4 requires full-speed decode without --profile")
    if args.ids and not args.model:
        ap.error("--ids cần --model")
    if args.cap is not None and args.cap < 1:
        ap.error("--cap phải dương")
    if (args.pin_ram is not None and args.pin_ram < 0) or (args.tail is not None and args.tail < 0):
        ap.error("--pin-ram và --tail không được âm")
    if args.tokens < 1 or args.pairs < 1 or (args.logs and args.pairs != 1):
        ap.error("Cần số token và số cặp dương, --logs chỉ nhận một cặp")
    if args.ids:
        prompt = list(map(int, re.split(r"[,\s]+", args.ids.read_text(encoding="utf-8-sig").strip())))
        if len(prompt) + args.tokens - 1 > args.ctx:
            ap.error("ctx quá nhỏ cho prompt và phần sinh")
    if args.out_dir:
        args.out_dir.mkdir(parents=True)
    ratios = []
    for pair in range(args.pairs):
        results = {}
        for i in ([0, 1] if pair % 2 == 0 else [1, 0]):
            mode = args.mode if i else 0
            text = (args.logs[i].read_text(encoding="utf-8-sig") if args.logs
                    else bench(args, mode, pair, i))
            ids, speed, rows = parse(text, args.tokens)
            if args.ids and ids[:-args.tokens] != prompt:
                raise ValueError("Prompt khác file ID")
            slots = re.search(r"(\d+) slot expert", text)
            if args.cap and (not slots or int(slots[1]) != args.cap):
                raise ValueError("Không cấp đủ số slot yêu cầu")
            results[i] = ids, speed
            label = f"{args.stage}={mode}" if args.stage else "AB"[i]
            prefill = re.search(r"^prefill: (.*)", text, re.M)
            print(f"{label} {speed:.2f} tok/s slots={slots[1] if slots else '?'} "
                  f"prefill={prefill[1] if prefill else '?'}", flush=True)
            if args.stage == "G4":
                stat = re.search(r"^LLMK_GPU_G4=(\d+) attempts=(\d+) reused=(\d+)", text, re.M)
                if (int(stat[1]) if stat else 0) != mode:
                    raise ValueError("Unexpected G4 mode")
                if stat:
                    print(f"  reused={stat[3]}/{stat[2]}")
            if rows:
                field = (args.stage or "").lower() + "_mode"
                if args.stage and any(field in r and int(r[field]) != mode for r in rows):
                    raise ValueError(f"Chế độ {args.stage} thực tế khác với chế độ cần so")
                if args.stage == "G3":
                    print("  graphs", rows[-1].get("hc_graphs", "?"),
                          "launches", rows[-1].get("hc_graph_launches", "?"))
                if len(rows) != args.tokens:
                    raise ValueError("Thiếu profile từng bước")
                print("  all", metrics(rows))
                if len(rows) > 16:
                    print("  first16", metrics(rows[:16]))
                    print("  rest", metrics(rows[16:]))
            elif args.profile:
                raise ValueError("Thiếu profile")
        (a, old), (b, new) = results[0], results[1]
        if a[:-args.tokens] != b[:-args.tokens]:
            raise ValueError("Hai prompt khác nhau")
        if a != b:
            step = next(j for j, (x, y) in enumerate(zip(a, b)) if x != y)
            raise ValueError(f"ID sinh khác tại bước {1 + step + args.tokens - len(a)}")
        print(f"IDs={args.tokens}/{args.tokens}", flush=True)
        if args.logits:
            paths = [args.out_dir / f"{pair + 1}-{k}.bin" for k in "AB"]
            size = paths[0].stat().st_size
            if not size or size % (4 * args.tokens) or paths[1].stat().st_size != size:
                raise ValueError("Kích thước logits không hợp lệ")
            if sha(paths[0]) != sha(paths[1]):
                with paths[0].open("rb") as x, paths[1].open("rb") as y:
                    width = size // args.tokens
                    step = next(j for j in range(args.tokens) if x.read(width) != y.read(width))
                raise ValueError(f"Logits khác tại bước {step + 1}")
            print("logits SHA256", sha(paths[0]))
        elif not args.profile and not rows:
            print(f"speedup={new / old:.3f}x")
            ratios.append(new / old)
    if ratios:
        print(f"Median={statistics.median(ratios):.3f}x "
              f"range={min(ratios):.3f}..{max(ratios):.3f}x")


if __name__ == "__main__":
    main()
