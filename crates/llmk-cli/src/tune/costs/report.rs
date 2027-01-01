//! Phần in của `tune --costs`.

use super::*;

/// Ước lượng của một hệ số ở từng vòng đo.
struct Value(Vec<f64>);

impl Value {
    /// Trung vị qua các vòng, `None` khi không vòng nào đo được.
    fn mid(&self) -> Option<f64> {
        (!self.0.is_empty()).then(|| median(&self.0))
    }

    fn row(&self, name: &str, built: Option<f64>, show: fn(f64) -> String) {
        let mid = self.mid().map_or_else(|| "-".to_string(), show);
        let each = range(&self.0).map_or_else(String::new, |(low, high)| {
            format!("{} … {}", show(low), show(high))
        });
        let built = built.map_or_else(String::new, show);
        println!("{name:<38} {mid:>10} {each:>22} {built:>10}");
    }
}

pub(super) fn intro(key: &Key, probe: &Probe<'_>, repeats: u32) {
    llmk_env::say!(
        "llmk tune --costs: {} · driver {} · {} · ngữ cảnh {} · prompt {} token · {} lượt ngắn và {} lượt nhiều cỡ · đo {repeats} vòng, mỗi vòng ba phiên",
        "llmk tune --costs: {} · driver {} · {} · context {} · prompt of {} tokens · {} short turns and {} mixed-size turns · rounds: {repeats}, three sessions each",
        key.device,
        key.driver,
        key.model,
        probe.job.ctx,
        probe.head.len(),
        probe.plan.short,
        probe.plan.cycles * COST_SIZES.len()
    );
    let need = probe.plan.short * COST_READ
        + probe.plan.cycles * (cycle_len() - COST_SIZES.len() * COST_WRITE as usize);
    if probe.tail.len() < need {
        llmk_env::say!(
            "llmk tune --costs: phần nối tiếp có {} token, phép đo đọc {need} token nên văn bản bị lặp lại. Văn bản lặp dễ trúng cache expert hơn văn bản thật, `c` đo ra sẽ thấp. Prompt từ {} token thì không lặp",
            "llmk tune --costs: the follow-up text has {} tokens and the measurement reads {need}, so the text repeats. Repeated text hits the expert cache more often than real text, so `c` will read low. A prompt of {} tokens or more does not repeat",
            probe.tail.len(),
            need * 3 / 2 + 1
        );
    }
}

/// Một dòng sau mỗi vòng: tổng giây các lượt ngắn của từng phiên.
pub(super) fn progress(
    round: u32,
    repeats: u32,
    base: &Trace,
    small: &Trace,
    capped: Option<(usize, &Trace)>,
) {
    let capped = capped.map_or_else(String::new, |(cap, trace)| {
        llmk_env::text!(
            " · cache {cap} ô: {:.2}",
            " · cache of {cap} slots: {:.2}",
            trace.secs()
        )
    });
    llmk_env::say!(
        "  vòng {round}/{repeats}, giây cho các lượt ngắn: nền {:.2} · nấc K/V {KV_STEP_MIN}: {:.2}{capped}",
        "  round {round}/{repeats}, seconds for the short turns: baseline {:.2} · KV step {KV_STEP_MIN}: {:.2}{capped}",
        base.secs(),
        small.secs()
    );
}

pub(super) fn report(runs: &Runs) {
    let Some(first) = runs.base.first() else {
        return;
    };
    let pairs = |other: &[Trace], one: fn(&Trace, &Trace) -> Option<f64>| {
        Value(
            runs.base
                .iter()
                .zip(other)
                .filter_map(|(base, other)| one(base, other))
                .collect(),
        )
    };
    let moved = pairs(&runs.small, move_ms);
    let byte = pairs(&runs.capped, byte_ms);
    let fits: Vec<Paths> = runs.base.iter().filter_map(|t| paths(&t.mixed)).collect();
    let path = |part: fn(&Paths) -> f64| Value(fits.iter().map(part).collect());
    let (a, b, f) = (path(|p| p.a), path(|p| p.b), path(|p| p.f));
    let fixed = |v: f64| format!("{v:.1}");
    llmk_env::show!(
        "{:<38} {:>10} {:>22} {:>10}",
        "{:<38} {:>10} {:>22} {:>10}",
        llmk_env::tr!("hệ số", "coefficient"),
        llmk_env::tr!("đo được", "measured"),
        llmk_env::tr!("từng vòng", "per round"),
        llmk_env::tr!("có sẵn", "built in")
    );
    moved.row(
        llmk_env::tr!("R  một lần nới K/V (ms)", "R  one KV growth (ms)"),
        Some(KV_MOVE_MS),
        fixed,
    );
    byte.row(
        llmk_env::tr!(
            "c  một byte VRAM (ms mỗi token)",
            "c  one byte of VRAM (ms per token)"
        ),
        Some(VRAM_BYTE_MS),
        |v| format!("{v:.1e}"),
    );
    a.row(
        llmk_env::tr!(
            "a  lô tiếp sức (ms mỗi token)",
            "a  relay lots (ms per token)"
        ),
        None,
        fixed,
    );
    b.row(
        llmk_env::tr!("b  lô lớn (ms mỗi token)", "b  large batch (ms per token)"),
        None,
        fixed,
    );
    f.row(
        llmk_env::tr!(
            "F  lô lớn, phần cố định (ms)",
            "F  large batch, fixed part (ms)"
        ),
        None,
        fixed,
    );
    let (from, to, _) = span(first);
    llmk_env::show!(
        "R và c đo ở ngữ cảnh {from} tới {to} token, với {} ô cache expert. R là trung bình của {} lần nới K/V mỗi vòng.",
        "R and c were measured at a context of {from} to {to} tokens, with {} expert cache slots. R is the mean of {} KV growths per round.",
        first.card.cap,
        runs.small.first().map_or(0, moves)
    );
    let kv = (steady(&moved.0) && steady(&byte.0))
        .then(|| moved.mid().zip(byte.mid()))
        .flatten();
    let paths = a.mid().zip(b.mid()).zip(f.mid());
    conclude(first.card, kv, paths.map(|((a, b), f)| Paths { a, b, f }));
}

/// Hai quyết định mà các hệ số dẫn tới, cạnh giá trị llmk đang dùng.
fn conclude(card: Card, kv: Option<(f64, f64)>, paths: Option<Paths>) {
    let built = if card.cap >= KV_STEP_CACHE {
        llmk_decoder::kv_step_of(KV_STEP_AREA, card.kv_row)
    } else {
        KV_STEP_MIN
    };
    match kv.and_then(|(moved, byte)| step(moved, byte, card.kv_row)) {
        Some(step) => {
            llmk_env::show!(
                "Nấc nới K/V: {step} vị trí theo số đo, llmk đang dùng {built}.",
                "KV growth step: {step} positions from these numbers, llmk uses {built}."
            );
            if step != built {
                llmk_env::show!(
                    "Muốn thử nấc đó: đặt {}={step}.",
                    "To try that step: set {}={step}.",
                    llmk_env::GPU_KV_STEP.name
                );
            }
            if step < built {
                llmk_env::show!(
                    "Nấc nhỏ hơn thì nới K/V nhiều lần hơn. Trên Windows mỗi lần nới còn để lại VRAM không dùng lại được, phép đo ngắn này không thấy khoản đó; hãy thử trên phiên dài trước khi giữ nấc nhỏ.",
                    "A smaller step grows the KV cache more often. On Windows every growth also leaves VRAM that is not reused, which this short measurement does not see; try a long session before you keep a smaller step."
                );
            }
        }
        None => llmk_env::show!(
            "Nấc nới K/V: chưa kết luận được, vì R hoặc c không dương ở mọi vòng (chìm trong nhiễu, hoặc card không có cache expert). llmk đang dùng {built}.",
            "KV growth step: no conclusion, because R or c is not positive in every round (lost in noise, or the card has no expert cache). llmk uses {built}."
        ),
    }
    match paths.and_then(even) {
        Some(tokens) => llmk_env::show!(
            "Hoà vốn giữa lô tiếp sức và lô lớn: {tokens:.0} token theo số đo, llmk đang đổi đường sau {STEP_MAX} token.",
            "Break-even between relay lots and a large batch: {tokens:.0} tokens from these numbers, llmk switches after {STEP_MAX} tokens."
        ),
        None => llmk_env::show!(
            "Hoà vốn giữa lô tiếp sức và lô lớn: không tính được từ số đo này. llmk đang đổi đường sau {STEP_MAX} token.",
            "Break-even between relay lots and a large batch: cannot be computed from these numbers. llmk switches after {STEP_MAX} tokens."
        ),
    }
    llmk_env::show!("Không có cấu hình nào bị đổi.", "No setting was changed.");
}
