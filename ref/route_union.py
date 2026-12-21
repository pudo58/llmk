"""Thống kê hợp khóa expert từ LLMK_ROUTE_TRACE, chỉ ghép các bước liên tiếp."""

import argparse
from pathlib import Path
from statistics import mean


def read_trace(lines):
    steps = {}
    seen = set()
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            step, layer, *ids, mask = map(int, line.split())
        except ValueError as err:
            raise ValueError(f"dòng {line_no} không đúng định dạng") from err
        if len(ids) != 8 or min(step, layer, *ids) < 0 or not 0 <= mask <= 255:
            raise ValueError(f"dòng {line_no} cần bước, lớp, 8 ID và mặt nạ 8 bit")
        if (step, layer) in seen:
            raise ValueError(f"dòng {line_no} lặp bước {step}, lớp {layer}")
        seen.add((step, layer))
        keys, misses = steps.setdefault(step, (set(), set()))
        for i, expert in enumerate(ids):
            key = layer, expert
            keys.add(key)
            if not mask & (1 << i):
                misses.add(key)
    if not steps:
        raise ValueError("trace rỗng")
    return steps


def windows(steps, n):
    for start in sorted(steps):
        if all(start + i in steps for i in range(n)):
            yield [steps[start + i] for i in range(n)]


def stats(counts):
    """Phân vị theo hạng gần nhất, cùng quy ước với LLMK_TIMING."""
    counts.sort()
    size = len(counts)
    p50 = counts[(size * 50 + 99) // 100 - 1]
    p95 = counts[(size * 95 + 99) // 100 - 1]
    return f"{mean(counts):7.2f} {p50:4} {p95:4}"


def report(steps):
    print(" n    cửa sổ     hợp TB  p50  p95   trượt TB  p50  p95")
    for n in range(1, 5):
        totals, misses = [], []
        for window in windows(steps, n):
            keys, cold = zip(*window)
            totals.append(len(set.union(*keys)))
            misses.append(len(set.union(*cold)))
        result = f"{stats(totals)}    {stats(misses)}" if totals else "—"
        print(f"{n:2} {len(totals):9}    {result}")
    overlap = [len(a & b) / len(a) for (a, _), (b, _) in windows(steps, 2)]
    rate = f"{mean(overlap):.2%}" if overlap else "—"
    print(f"Trùng hai bước liền nhau (TB số khóa chung / số khóa bước trước) {rate}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        with args.trace.open(encoding="utf-8-sig") as src:
            report(read_trace(src))
    except (OSError, ValueError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
