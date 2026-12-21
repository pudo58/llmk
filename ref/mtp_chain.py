"""Chấm một lượt bench CPU tự sinh greedy, không dùng --force-ids.

python -X utf8 -I ref/mtp_chain.py bench.err --json bench.json
Nếu bỏ --json, dùng main của mtp_probe. t bắt đầu từ 0, y1 đoán token_ids[t+1].
"""

import argparse
import json
import math
from pathlib import Path
import re
import sys


def read_text(path):
    raw = path.read_bytes()
    # PowerShell 5 có thể ghi tệp chuyển hướng dưới dạng UTF-16.
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    return raw.decode(encoding, errors="replace")


def parse_log(text):
    """Một dòng chain và một dòng probe cho mỗi t. Không nối qua lỗ hổng."""
    probes, chains, timing = {}, {}, {}
    for line in text.splitlines():
        match = re.match(r"(prefill|generate):\s+(\d+)\s+token\b", line)
        if match:
            timing[match[1]] = int(match[2])
        if not line.startswith(("mtp_probe ", "mtp_chain ")):
            continue
        kind, *fields = line.split()
        data = dict(item.split("=", 1) for item in fields)
        if kind == "mtp_probe":
            t = int(data["pos"]) - 1
            if t in probes:
                raise ValueError(f"trùng probe t={t}, cần log của một lượt")
            probes[t] = int(data["main"]), int(data["A"])
        else:
            t = int(data.pop("t"))
            if t in chains:
                raise ValueError(f"trùng chain t={t}, cần log của một lượt")
            depth = len(data) // 2
            if not 1 <= depth <= 3 or len(data) != 2 * depth:
                raise ValueError(f"chain không đủ cặp y, m tại t={t}")
            chain = [(int(data[f"y{i}"]), float(data[f"m{i}"])) for i in range(1, depth + 1)]
            if any(not math.isfinite(m) or m < 0 for _, m in chain):
                raise ValueError(f"biên logit không hợp lệ tại t={t}")
            chains[t] = chain
    if not chains:
        raise ValueError("không có mtp_chain trong stderr")
    if len({len(row) for row in chains.values()}) != 1:
        raise ValueError("độ sâu thay đổi giữa các dòng")
    for t, (_, a) in probes.items():
        if t not in chains or chains[t][0][0] != a:
            raise ValueError(f"thiếu chain hoặc A khác y1 tại t={t}")
    return probes, chains, timing


def samples(text, ids=None, prompt_len=None):
    probes, chains, timing = parse_log(text)
    # bench prefill toàn bộ prompt trừ token cuối, rồi mới sinh ID đầu tiên.
    start = timing.get("prefill")
    count = timing.get("generate")
    if prompt_len is not None:
        if prompt_len < 1 or (start is not None and start != prompt_len - 1):
            raise ValueError("--prompt-len không hợp lệ hoặc không khớp prefill")
        start = prompt_len - 1
    if start is None:
        if count is None:
            raise ValueError("thiếu mốc prefill/generate, hãy truyền --prompt-len")
        start = max(chains) + 1 - count
    end = max(chains) + 1
    if start < 0 or (count is not None and end - start != count):
        raise ValueError("số bước không khớp generate")
    if ids is not None:
        if not isinstance(ids, list) or len(ids) != end + 1 or any(type(x) is not int for x in ids):
            raise ValueError("token_ids phải gồm cả prompt và đúng số token sinh")
    # Không có H[-1] thật, kể cả khi dựng KV0.
    first = max(1, start)
    if first >= end or any(t not in chains for t in range(first, end)):
        raise ValueError("thiếu mtp_chain trong phần tự sinh")
    rows = [chains[t] for t in range(first, end)]
    if ids is None:
        truth = [probes[t][0] for t in range(first, end)]
    else:
        truth = ids[first + 1:]
        diff = sum(t in probes and probes[t][0] != x for t, x in enumerate(truth, first))
        if diff:
            print(f"Cảnh báo main khác JSON ở {diff} bước, dùng JSON. Kiểm tra cặp tệp và chế độ greedy.",
                  file=sys.stderr)
    return first, rows, truth


def score(rows, truth):
    """Giữ mọi đích đã biết cho q. Chỉ chấm bước i nếu đúng cả i-1 bước trước."""
    eligible = [[] for _ in rows[0]]
    accepted = []
    for j, row in enumerate(rows):
        prefix = 0
        for i, (guess, margin) in enumerate(row):
            if j + i >= len(truth):
                break
            hit = guess == truth[j + i]
            eligible[i].append((margin, hit))
            if not hit:
                break
            prefix += 1
        accepted.append(prefix)
    return eligible, accepted


def ratio(n, total):
    return f"{n}/{total} ({n / total:.2%})" if total else "0/0 (n/a)"


def report(rows, truth, thresholds):
    eligible, accepted = score(rows, truth)
    for label, group in zip(("q1", "q2|1", "q3|2"), eligible):
        print(f"{label} = {ratio(sum(hit for _, hit in group), len(group))}")

    # Cùng tập điểm bắt đầu cho mọi P_i trong A_d. Bỏ d-1 đuôi thiếu đích.
    print("A_d = 1 + tổng P_i trên các cửa sổ đủ d đích")
    for d in range(1, len(eligible) + 1):
        n = len(rows) - d + 1
        if n <= 0:
            print(f"A{d} = n/a (n=0)")
            continue
        extra = sum(min(prefix, d) for prefix in accepted[:n])
        print(f"A{d} = {1 + extra / n:.5f} (n={n})")

    print("Ngưỡng riêng từng bước. Cột đầu tính trên mọi hàng còn đích, hai cột sau chỉ xét tiền tố đúng.")
    print("i   m_i >=     đoán / mọi hàng           đoán / tiền tố đúng       đúng / đoán")
    for i, group in enumerate(eligible, 1):
        margins = [row[i - 1][1] for row in rows[:max(0, len(rows) - i + 1)]]
        for threshold in thresholds:
            coverage = ratio(sum(m >= threshold for m in margins), len(margins))
            kept = [hit for margin, hit in group if margin >= threshold]
            print(f"{i}   {threshold:6g}     {coverage:25} {ratio(len(kept), len(group)):25} "
                  f"{ratio(sum(kept), len(kept))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("--json", type=Path, help="stdout của cùng lượt bench --json")
    parser.add_argument("--prompt-len", type=int, help="số ID prompt nếu log thiếu mốc bench")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0, 0.5, 1, 2, 4, 8])
    args = parser.parse_args()
    try:
        ids = json.loads(read_text(args.json))["token_ids"] if args.json else None
        first, rows, truth = samples(read_text(args.stderr), ids, args.prompt_len)
    except (OSError, ValueError, KeyError, TypeError) as err:
        parser.error(f"không đọc được dữ liệu ({err})")
    source = "token_ids" if args.json else "main"
    print(f"Greedy từ {source}, t={first}..{first + len(rows) - 1}, depth={len(rows[0])}")
    report(rows, truth, args.thresholds)


if __name__ == "__main__":
    main()
