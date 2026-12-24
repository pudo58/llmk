"""Kiểm một thay đổi trước khi ghép: một lệnh, từ định dạng tới logits trên model thật.

    python -X utf8 ref/check.py                    mọi nhóm trừ kl, khoảng 12 phút
    python -X utf8 ref/check.py code unit          chỉ các nhóm này
    python -X utf8 ref/check.py prompts --only docs,rust
    python -X utf8 ref/check.py prompts --old CŨ   so với một binary khác thay vì mã băm đã lưu
    python -X utf8 ref/check.py --list             các nhóm
    python -X utf8 ref/check.py --data             chỉ kiểm dữ liệu chuẩn, không cần card (CI)

Mã băm logits chỉ dùng được trên cùng loại card và CPU (ref/fixtures/gate/hashes.json). Máy khác: dựng `main`
rồi so bằng `--old`, hoặc `--save --exe BẢN_MAIN` một lần để có mã cho máy đó. Chi tiết: docs/DEVELOPER.vi.md.
"""
import argparse
import json
import os
import re
import shutil
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from gate import groups, machine
from gate.run import DATA, ROOT, STEPS, Runner, prompts
from gate.score import band, controls

HASHES = DATA / "hashes.json"


def data():
    """Dữ liệu chuẩn còn đủ và khớp nhau. Trả danh sách lỗi."""
    wrong = []
    texts, known = prompts(), controls()
    if len(texts) != 12 or set(texts) != set(known):
        return ["prompts.txt và kl_controls.json không cùng 12 tên"]
    for name, (ids, forced) in texts.items():
        marks = [*known[name]["kl"].values(), *known[name]["right"].values()]
        if not ids or len(forced) != STEPS or len(marks) != 8 or any(len(row) != STEPS for row in marks):
            wrong.append(f"{name}: thiếu id hay số đo đối chứng")
    if not wrong and band(known) != (60, 4, 8):
        wrong.append(f"mức cho phép của nhóm kl đã đổi: {band(known)}")
    tags = {tag for name in groups.CONFIGS for tag in (name, f"{name}-pin")}
    for where, known in json.loads(HASHES.read_text(encoding="utf8"))["machines"].items():
        for group, names in (("prompts", set(texts)), ("configs", tags)):
            row = known.get(group, {})
            if set(row) != names or not all(re.fullmatch("[0-9a-f]{64}", v) for v in row.values()):
                wrong.append(f"{where}: nhóm {group} thiếu mã băm")
    return wrong


def build():
    print("dựng llmk --release", flush=True)
    sp.run(["cargo", "build", "--release", "-p", "llmk-cli"], cwd=ROOT, check=True, stderr=sp.DEVNULL)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    return target / "release" / ("llmk.exe" if os.name == "nt" else "llmk")


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("groups", nargs="*", metavar="NHÓM", help=", ".join(groups.GROUPS))
    p.add_argument("--exe", type=Path, help="binary cần kiểm; bỏ trống thì dựng từ mã nguồn")
    p.add_argument("--old", type=Path, help="binary làm chuẩn thay cho mã băm")
    p.add_argument("--only", default="", metavar="TÊN,...", help="chỉ các đoạn văn hay cấu hình này")
    p.add_argument("--model", type=Path, help="mặc định LLMK_GGUF, rồi ~/models/Qwen4-35B-A3B-Q4_K_M.gguf")
    p.add_argument("--save", action="store_true", help="ghi mã băm của --exe làm chuẩn cho máy này")
    p.add_argument("--keep", type=Path, help="giữ dump, log và bản FP32 ở đây")
    p.add_argument("--list", action="store_true")
    p.add_argument("--data", action="store_true")
    args = p.parse_args()
    unknown = [g for g in args.groups if g not in groups.GROUPS]
    if unknown:
        p.error(f"không có nhóm {', '.join(unknown)}")
    args.only = set(filter(None, args.only.split(",")))
    if unknown := args.only - set(prompts()) - set(groups.CONFIGS):
        p.error(f"không có tên {', '.join(sorted(unknown))}")
    if args.save and (args.old or args.only or not args.exe):
        p.error("--save cần --exe là bản đã biết đúng, và không đi với --old hay --only")
    return args


def prepare(args, chosen, work):
    """Chuẩn bị binary, model và mã chuẩn cho các nhóm đã chọn."""
    model = args.model or Path(os.environ.get("LLMK_GGUF") or Path.home() / "models/Qwen4-35B-A3B-Q4_K_M.gguf")
    run = SimpleNamespace(new=Runner(args.exe or "llmk", model.absolute(), work), old=None, save=args.save,
                          known={}, store=(args.keep or work) / "fp32", hashes=None,
                          pick=lambda rows: [row for row in rows.items() if not args.only or row[0] in args.only])
    if not chosen & (groups.NEEDS_EXE | {"chat"}):
        return run
    if not model.exists():
        raise SystemExit(f"không thấy {model}, đặt --model hoặc LLMK_GGUF")
    if busy := machine.others():
        raise SystemExit(f"llmk đang chạy (tiến trình {', '.join(busy)}), hãy tắt trước khi kiểm")
    if not chosen & groups.NEEDS_EXE:
        return run
    run.new.exe = (args.exe or build()).absolute()
    if args.old:
        run.old = Runner(args.old.absolute(), model.absolute(), work / "old")
        run.old.work.mkdir()
        return run
    run.hashes = json.loads(HASHES.read_text(encoding="utf8"))
    stamp, here = machine.stamp(model), machine.name()
    if run.hashes["model"] != stamp:
        raise SystemExit("file model khác với file dùng để lấy mã chuẩn, hãy so bằng --old")
    if here not in run.hashes["machines"] and not args.save and chosen != {"kl"}:
        raise SystemExit(f"chưa có mã chuẩn cho máy này ({here}).\nDựng bản main rồi so bằng --old, hoặc chạy "
                         "--save --exe BẢN_MAIN một lần.")
    run.known = run.hashes["machines"].setdefault(here, {})
    return run


def main():
    args = options()
    if args.list:
        for name, (_, about) in groups.GROUPS.items():
            print(f"{name:9} {about}")
        return 0
    if wrong := data() if not args.save else []:
        print("\n".join(wrong))
        return 1
    if args.data:
        print("dữ liệu chuẩn đủ")
        return 0
    chosen = args.groups or (["prompts", "configs"] if args.save else [g for g in groups.GROUPS if g != "kl"])
    work = args.keep or Path(tempfile.mkdtemp(prefix="llmk-check-"))
    work.mkdir(parents=True, exist_ok=True)
    began, failed = time.monotonic(), {}
    with machine.lock():
        try:
            run = prepare(args, set(chosen), work.absolute())
        except SystemExit:
            if not args.keep:
                shutil.rmtree(work, ignore_errors=True)
            raise
        for name in (g for g in groups.GROUPS if g in chosen):
            check, about = groups.GROUPS[name]
            print(f"{name}: {about}", flush=True)
            failed[name] = check(run)
    if args.save and not any(failed.values()):
        HASHES.write_text(json.dumps(run.hashes, ensure_ascii=False, indent=1) + "\n", encoding="utf8", newline="\n")
    bad = {name: wrong for name, wrong in failed.items() if wrong}
    print(f"\n{'HỎNG' if bad else 'ĐẠT'} sau {(time.monotonic() - began) / 60:.1f} phút")
    for name, wrong in bad.items():
        print(f"  {name}: {len(wrong)} lỗi: {', '.join(wrong)}")
    if bad and groups.NEEDS_EXE & set(bad):
        print(f"  dump và log còn ở {work}")
    elif not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    return min(len(bad), 100)


if __name__ == "__main__":
    sys.exit(main())
