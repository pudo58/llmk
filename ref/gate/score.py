"""KL và top-1 giữa hai dump logits, và cổng KL v2 (15/12/2026).

Bốn bản đối chứng m0, m6, m7, m8 đều tính bằng FP32, chỉ khác thứ tự cộng, nên độ lệch của chúng là nhiễu vốn
có. Ứng viên đạt khi nó không lệch nhiều hơn mức mà chính một bản đối chứng lệch khi bị đem ra chấm cùng cách.
"""
import json
import math

from .run import DATA, STEPS, rows


def top(row):
    """Vị trí lớn nhất, bằng nhau thì lấy vị trí cuối như `Iterator::max_by` của Rust."""
    return len(row) - 1 - row[::-1].index(max(row))


def soft(row):
    """(xác suất, log của tổng mũ)."""
    peak = max(row)
    powers = [math.exp(v - peak) for v in row]
    total = math.fsum(powers)
    return [v / total for v in powers], math.log(total) + peak


def divergence(ref, new):
    """KL(ref || new) của một bước."""
    p, a = soft(ref)
    _, b = soft(new)
    return max(math.fsum(w * (x - y) for w, x, y in zip(p, ref, new) if w) - a + b, 0.0)


def compare(ref, new, steps):
    """(KL từng bước, top-1 của ref, top-1 của new)."""
    pairs = list(zip(rows(ref, steps), rows(new, steps)))
    return [divergence(a, b) for a, b in pairs], [top(a) for a, _ in pairs], [top(b) for _, b in pairs]


def summary(ref, new, steps):
    kl, a, b = compare(ref, new, steps)
    same = sum(x == y for x, y in zip(a, b))
    return f"KL trung bình {sum(kl) / steps:.2e}, lớn nhất {max(kl):.2e}, token đứng đầu trùng {same}/{steps}"


def controls():
    """{đoạn: {ref: mã bản FP32, right: {đối chứng: đúng token đứng đầu từng bước}, kl: {đối chứng: KL}}}."""
    known = json.loads((DATA / "kl_controls.json").read_text(encoding="ascii"))
    for row in known.values():
        row["right"] = {c: [x == "1" for x in marks] for c, marks in row["right"].items()}
    return known


def count(seen, base, known):
    """(số bước vượt trần, số đoạn có KL trung bình vượt, số lỗi token đứng đầu mới) so với các đối chứng `base`.

    `seen`: {đoạn: (KL từng bước, đúng token đứng đầu từng bước)}. Lỗi mới là lỗi ở bước mà m0 đúng.
    """
    steps = means = wrong = 0
    for name, (kl, right) in seen.items():
        rows = [known[name]["kl"][c] for c in base]
        for i, value in enumerate(kl):
            most = max(row[i] for row in rows)
            steps += value > most + 0.10 * max(most, 5e-4)
            wrong += not right[i] and known[name]["right"]["m0"][i]
        means += sum(kl) / STEPS > max(sum(row) / STEPS for row in rows)
    return steps, means, wrong


def band(known):
    """Mức cao nhất mà một đối chứng nhận được khi ba bản kia chấm nó: 60, 4 và 8 với dữ liệu ngày 15/12/2026."""
    names = list(next(iter(known.values()))["kl"])
    scores = []
    for c in names:
        seen = {name: (row["kl"][c], row["right"][c]) for name, row in known.items()}
        scores.append(count(seen, [o for o in names if o != c], known))
    return tuple(max(row[i] for row in scores) for i in range(3))


def judge(seen):
    """Chấm ứng viên trên đủ 12 đoạn: [(chỉ số, điểm, mức cho phép)]. Điểm là trung bình của bốn bộ ba đối chứng."""
    known = controls()
    names = list(next(iter(known.values()))["kl"])
    scores = [count(seen, [o for o in names if o != d], known) for d in names]
    marks = [sum(row[i] for row in scores) / len(scores) for i in range(3)]
    return list(zip(("bước vượt trần", "đoạn vượt KL trung bình", "lỗi token đứng đầu mới"), marks, band(known)))
