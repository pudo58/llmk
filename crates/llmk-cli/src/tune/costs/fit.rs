//! Phép tính của `tune --costs`: đọc dòng của tiến trình con, so từng lượt, khớp đường thẳng.

use super::*;

/// `(số token, giây)` của dòng thời gian bắt đầu bằng `label`, bản tiếng Việt hay tiếng Anh. Số giây in ra
/// chỉ có hai chữ số thập phân nên giây được tính lại từ tốc độ.
pub(super) fn stamp(line: &str, label: &str) -> Option<(usize, f64)> {
    let rest = line.strip_prefix(label)?;
    let tokens: usize = rest.split_whitespace().next()?.parse().ok()?;
    let (_, tail) = rest.rsplit_once('(')?;
    let rate: f64 = tail.split_whitespace().next()?.parse().ok()?;
    let secs = if rate > 0.0 {
        tokens as f64 / rate
    } else {
        0.0
    };
    Some((tokens, secs))
}

/// Đọc dòng `LLMK_GPU_MEM phase=decode_done …`: số ô cache expert lúc viết, byte mỗi ô, byte K/V mỗi vị
/// trí và số vị trí K/V đang cấp. Dòng của pha khác thì bỏ qua.
pub(super) fn card(line: &str) -> Option<Card> {
    const MIB: f64 = (1u64 << 20) as f64;
    let line = line.strip_prefix("LLMK_GPU_MEM ")?;
    let field = |key: &str| {
        line.split_whitespace()
            .find_map(|word| word.strip_prefix(key)?.strip_prefix('='))
    };
    if field("phase")? != "decode_done" {
        return None;
    }
    let (_, cap) = field("slots")?.split_once('/')?;
    let experts: f64 = field("experts")?.parse().ok()?;
    let held: f64 = field("expert_cap")?.parse().ok()?;
    Some(Card {
        cap: cap.parse().ok()?,
        slot: if held > 0.0 {
            experts * MIB / held
        } else {
            0.0
        },
        kv_row: field("kv_row")?.parse().ok()?,
        kv_cap: field("kv_cap")?.parse().ok()?,
    })
}

/// Chuỗi lượt vừa `ctx` sau prompt `prompt` token: ưu tiên đủ lượt ngắn, rồi tới các vòng nhiều cỡ. `None`
/// khi không đủ chỗ cho `COST_ROUNDS_MIN` lượt ngắn và một vòng.
pub(super) fn plan(prompt: usize, ctx: u32) -> Option<Plan> {
    let free = (ctx as usize).checked_sub(prompt + COST_WRITE as usize + 1)?;
    let short = (free.checked_sub(cycle_len())? / round_len()).min(COST_ROUNDS);
    if short < COST_ROUNDS_MIN {
        return None;
    }
    let cycles = ((free - short * round_len()) / cycle_len()).min(COST_CYCLES);
    Some(Plan { short, cycles })
}

/// Số vị trí một lượt ngắn chiếm.
pub(super) fn round_len() -> usize {
    COST_READ + COST_WRITE as usize
}

/// Số vị trí một vòng nhiều cỡ chiếm.
pub(super) fn cycle_len() -> usize {
    let read: usize = COST_SIZES.iter().map(|quarters| size(*quarters)).sum();
    read + COST_SIZES.len() * COST_WRITE as usize
}

/// Số token của lượt đọc cỡ `quarters` phần tư `STEP_MAX`.
pub(super) fn size(quarters: usize) -> usize {
    quarters * STEP_MAX / 4
}

/// Số vị trí phép đo đầy đủ cần sau prompt.
pub(super) fn full_len() -> usize {
    COST_WRITE as usize + 1 + COST_ROUNDS * round_len() + COST_CYCLES * cycle_len()
}

/// Khoảng vị trí và số token của các lượt ngắn được tính: `(từ, tới, token)`.
pub(super) fn span(trace: &Trace) -> (usize, usize, usize) {
    let len = |round: &Round| round.new + round.written;
    let warm: usize = trace.short.iter().take(COST_WARM).map(len).sum();
    let rest: usize = trace.short.iter().skip(COST_WARM).map(len).sum();
    (trace.start + warm, trace.start + warm + rest, rest)
}

/// Các cặp lượt ngắn được tính của hai phiên chạy cùng chuỗi lượt.
fn pairs<'a>(base: &'a Trace, other: &'a Trace) -> impl Iterator<Item = (&'a Round, &'a Round)> {
    base.short.iter().zip(&other.short).skip(COST_WARM)
}

/// Số lượt ngắn được tính mà K/V bị dời.
pub(super) fn moves(trace: &Trace) -> usize {
    let counted = trace.short.iter().skip(COST_WARM);
    counted.filter(|round| round.moved).count()
}

/// `R` tính bằng ms, từ một phiên nền và một phiên nấc nhỏ: lượt mà chỉ phiên nấc nhỏ dời K/V chậm hơn
/// lượt cùng chỗ của phiên nền bao nhiêu, so với những lượt không phiên nào dời. Lấy trung bình trên các
/// lượt có dời và trung vị trên các lượt còn lại, vì một lượt bất kỳ có thể lệch vài chục ms. `None` khi
/// không có lượt nào chỉ phiên nấc nhỏ dời.
pub(super) fn move_ms(base: &Trace, small: &Trace) -> Option<f64> {
    let (mut moved, mut calm) = (Vec::new(), Vec::new());
    for (base, small) in pairs(base, small) {
        let gap = small.secs() - base.secs();
        match (small.moved, base.moved) {
            (true, false) => moved.push(gap),
            (false, false) => calm.push(gap),
            _ => {}
        }
    }
    if moved.is_empty() || calm.is_empty() {
        return None;
    }
    let mean = moved.iter().sum::<f64>() / moved.len() as f64;
    Some(1000.0 * (mean - median(&calm)))
}

/// `c` tính bằng ms mỗi token cho mỗi byte, từ một phiên nền và một phiên cache nhỏ: phần chậm thêm chia
/// cho số token và số byte cache bị bớt. `None` khi card không báo cỡ ô hoặc cache không nhỏ đi.
pub(super) fn byte_ms(base: &Trace, capped: &Trace) -> Option<f64> {
    let (_, _, tokens) = span(base);
    let slots = base.card.cap.checked_sub(capped.card.cap)?;
    let bytes = slots as f64 * base.card.slot;
    let late: f64 = pairs(base, capped)
        .map(|(base, capped)| capped.secs() - base.secs())
        .sum();
    (bytes > 0.0 && tokens > 0).then(|| 1000.0 * late / (tokens as f64 * bytes))
}

/// Đường thẳng `y = f + b·x` khớp bình phương tối thiểu, trả `(f, b)`. `None` khi mọi `x` bằng nhau.
pub(super) fn line(points: &[(f64, f64)]) -> Option<(f64, f64)> {
    let n = points.len() as f64;
    let (mx, my) = points
        .iter()
        .fold((0.0, 0.0), |(x, y), p| (x + p.0 / n, y + p.1 / n));
    let var: f64 = points.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let cov: f64 = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    (var > 0.0).then(|| (my - cov / var * mx, cov / var))
}

/// `a`, `b`, `F` tính bằng ms từ các lượt nhiều cỡ: lượt không quá `STEP_MAX` token đi lô tiếp sức và tốn
/// `a·n`, lượt dài hơn đi lô lớn và tốn `F + b·n`.
pub(super) fn paths(rounds: &[Round]) -> Option<Paths> {
    let (relay, batch): (Vec<&Round>, Vec<&Round>) =
        rounds.iter().partition(|round| round.new <= STEP_MAX);
    let tokens: usize = relay.iter().map(|round| round.new).sum();
    let secs: f64 = relay.iter().map(|round| round.read).sum();
    let points: Vec<(f64, f64)> = batch.iter().map(|r| (r.new as f64, r.read)).collect();
    let (fixed, each) = line(&points)?;
    (tokens > 0).then(|| Paths {
        a: 1000.0 * secs / tokens as f64,
        b: 1000.0 * each,
        f: 1000.0 * fixed,
    })
}

/// Số token mà hai đường tốn như nhau, `F/(a − b)`. `None` khi lô lớn không có phần cố định, hoặc mỗi
/// token của nó không rẻ hơn lô tiếp sức.
pub(super) fn even(paths: Paths) -> Option<f64> {
    (paths.f > 0.0 && paths.a > paths.b).then(|| paths.f / (paths.a - paths.b))
}

/// Nấc nới K/V cho `R` ms, `c` ms mỗi token mỗi byte và `row` byte K/V mỗi vị trí.
pub(super) fn step(move_ms: f64, byte_ms: f64, row: usize) -> Option<usize> {
    (move_ms > 0.0 && byte_ms > 0.0 && row > 0)
        .then(|| llmk_decoder::kv_step_of((2.0 * move_ms / byte_ms) as u64, row))
}

/// Nhỏ nhất và lớn nhất của các ước lượng từng vòng.
pub(super) fn range(values: &[f64]) -> Option<(f64, f64)> {
    let low = values.iter().copied().min_by(f64::total_cmp)?;
    let high = values.iter().copied().max_by(f64::total_cmp)?;
    Some((low, high))
}

/// Mọi vòng đều cho số dương: hệ số không chìm trong nhiễu.
pub(super) fn steady(values: &[f64]) -> bool {
    !values.is_empty() && values.iter().all(|value| *value > 0.0)
}
