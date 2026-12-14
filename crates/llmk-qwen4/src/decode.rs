use std::fmt;
use std::path::Path;

use crate::decoder::{DecoderError, GreedyDecoder};

pub struct DecodeRequest<'a> {
    pub model: &'a Path,
    pub ids: &'a [u32],
    pub ctx: u32,
    pub max_new: u32,
    pub ram_bytes: u64,
    pub state_bytes: u64,
    pub use_gpu: bool,
}

#[derive(Debug)]
pub enum DecodeError {
    Decoder(DecoderError),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decoder(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decoder(err) => Some(err),
        }
    }
}

impl From<DecoderError> for DecodeError {
    fn from(err: DecoderError) -> Self {
        Self::Decoder(err)
    }
}

/// Thời gian của một lần `decode_timed`, không gồm mở model và nạp expert.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeTiming {
    pub prefill_tokens: u32,
    pub prefill_secs: f64,
    pub gen_tokens: u32,
    pub gen_secs: f64,
    /// D7: lượt chạy dừng sớm vì bên gọi yêu cầu (`DecodeSession::run`).
    pub stopped: bool,
}

/// Teacher-force prompt, rồi greedy `max_new` token (mốc 7).
pub fn decode(request: DecodeRequest<'_>) -> Result<Vec<u32>, DecodeError> {
    decode_timed(request).map(|(ids, _)| ids)
}

/// Số token prompt mỗi lô prefill theo lớp (`LLMK_PREFILL_BATCH`, mặc định
/// `PREFILL_BATCH_DEFAULT`). `0` hoặc `1`: nạp từng token như trước. Bước 2: mặc định cả
/// prompt (tới 4096 token) một lô, nên mỗi expert lên card nhiều nhất một lần mỗi lớp.
pub const PREFILL_BATCH_DEFAULT: usize = 4096;

/// Số token cuối prompt luôn nạp từng token khi prefill theo lô (`LLMK_PREFILL_TAIL`).
/// Bước 1: mặc định 0; cache card được làm nóng từ tần suất router (`LLMK_PREFILL_WARM`).
pub const PREFILL_TAIL_DEFAULT: usize = 0;

/// Đuôi cũ khi cache RAM quá nhỏ để giữ tập expert của cửa sổ làm nóng (ít hơn nửa số
/// expert, vd. 8 GiB): ở đó đuôi từng token để lại thứ tự LRU RAM tốt hơn cho decode.
pub const PREFILL_TAIL_SMALL_RAM: usize = 128;

fn prefill_tail_for(dec: &GreedyDecoder) -> usize {
    if let Some(v) = llmk_env::PREFILL_TAIL.parse::<usize>() {
        return v;
    }
    let session = dec.session();
    let total = session
        .catalog()
        .map(|c| c.experts_per_layer as usize * c.layer_count())
        .unwrap_or(0);
    let cap = session.expert_cache().capacity();
    if total > 0 && cap.saturating_mul(2) < total {
        PREFILL_TAIL_SMALL_RAM
    } else {
        PREFILL_TAIL_DEFAULT
    }
}

fn prefill_batch() -> usize {
    parse_prefill_batch(llmk_env::PREFILL_BATCH.raw().as_deref())
}

fn parse_prefill_batch(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(PREFILL_BATCH_DEFAULT)
        .max(1)
}

#[cfg(test)]
mod prefill_batch_tests {
    use super::*;

    #[test]
    fn prefill_batch_knob_parses_and_clamps() {
        assert_eq!(parse_prefill_batch(None), PREFILL_BATCH_DEFAULT.max(1));
        assert_eq!(parse_prefill_batch(Some("0")), 1);
        assert_eq!(parse_prefill_batch(Some("1")), 1);
        assert_eq!(parse_prefill_batch(Some(" 64 ")), 64);
        assert_eq!(parse_prefill_batch(Some("x")), PREFILL_BATCH_DEFAULT.max(1));
    }
}

/// Như `decode`, kèm thời gian prefill và sinh token.
pub fn decode_timed(request: DecodeRequest<'_>) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
    if request.ids.is_empty() {
        return Ok((Vec::new(), DecodeTiming::default()));
    }
    check_ctx(request.ids, request.ctx)?;
    let open = std::time::Instant::now();
    let mut dec = GreedyDecoder::open_mode(
        request.model,
        request.ram_bytes,
        request.state_bytes,
        request.use_gpu,
    )?;
    let load_secs = open.elapsed().as_secs_f64();
    let turn = Turn {
        ids: request.ids,
        ctx: request.ctx,
        max_new: request.max_new,
        use_gpu: request.use_gpu,
    };
    run_on(&mut dec, &turn, load_secs, &|| false)
}

fn check_ctx(ids: &[u32], ctx: u32) -> Result<(), DecodeError> {
    if ids.len() > usize::try_from(ctx).unwrap_or(usize::MAX) {
        return Err(DecodeError::Decoder(crate::decoder::DecoderError::Layout(
            "prompt dài hơn ctx".into(),
        )));
    }
    Ok(())
}

/// D7: một model đã mở phục vụ lần lượt nhiều yêu cầu. Mỗi yêu cầu bắt đầu từ chuỗi rỗng:
/// `reset` trả KV, trạng thái DeltaNet và các bộ đếm theo chuỗi, còn trọng số và cache expert
/// được giữ cho yêu cầu sau. Chỉ một chuỗi chạy tại một thời điểm.
pub struct DecodeSession {
    dec: GreedyDecoder,
    use_gpu: bool,
    used: bool,
}

impl DecodeSession {
    pub fn open(
        model: &Path,
        ram_bytes: u64,
        state_bytes: u64,
        use_gpu: bool,
    ) -> Result<Self, DecodeError> {
        Ok(Self {
            dec: GreedyDecoder::open_mode(model, ram_bytes, state_bytes, use_gpu)?,
            use_gpu,
            used: false,
        })
    }

    /// Prefill `ids` rồi sinh tối đa `max_new` token. `stop` được hỏi trước mỗi lô prefill và
    /// trước mỗi bước sinh; trả `true` thì dừng, kết quả gồm phần đã sinh và
    /// `timing.stopped`. Lỗi hay dừng giữa chừng không ảnh hưởng yêu cầu sau.
    pub fn run(
        &mut self,
        ids: &[u32],
        ctx: u32,
        max_new: u32,
        stop: &dyn Fn() -> bool,
    ) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
        if ids.is_empty() {
            return Ok((Vec::new(), DecodeTiming::default()));
        }
        check_ctx(ids, ctx)?;
        if self.used {
            self.dec.reset()?;
        }
        self.used = true;
        let turn = Turn {
            ids,
            ctx,
            max_new,
            use_gpu: self.use_gpu,
        };
        run_on(&mut self.dec, &turn, 0.0, stop)
    }

    /// Bộ nhớ GPU của decoder, `None` khi chạy CPU.
    pub fn gpu_memory(&mut self) -> Option<crate::gpu::GpuMemory> {
        self.dec.gpu_memory()
    }
}

struct Turn<'a> {
    ids: &'a [u32],
    ctx: u32,
    max_new: u32,
    use_gpu: bool,
}

fn run_on(
    dec: &mut GreedyDecoder,
    request: &Turn<'_>,
    load_secs: f64,
    stop: &dyn Fn() -> bool,
) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
    let ctx = usize::try_from(request.ctx).unwrap_or(usize::MAX);
    let mut timing = DecodeTiming::default();
    let trace = llmk_env::TIMING.on();
    let mut steps = Vec::new();
    let mut out = request.ids.to_vec();
    let tick = std::time::Instant::now();
    if out.len() > 1 {
        let prompt = &out[..out.len() - 1];
        let mut batch = prefill_batch();
        let tail = prefill_tail_for(dec);
        // Đuôi prompt nạp từng token: cache RAM/VRAM về lại thứ tự "theo token" trước decode.
        let batched_end = if batch > 1 {
            prompt.len().saturating_sub(tail)
        } else {
            0
        };
        let mut at = 0;
        let mut last_batched = false;
        while at < prompt.len() {
            if stop() {
                timing.stopped = true;
                break;
            }
            if at >= batched_end {
                batch = 1;
            }
            let room = ctx.saturating_sub(dec.tokens_seen() as usize);
            if room == 0 {
                break;
            }
            let take = batch.min(batched_end.saturating_sub(at)).min(room);
            if take > 1 {
                if dec.prefill_batch(&prompt[at..at + take])? {
                    timing.prefill_tokens += take as u32;
                    at += take;
                    last_batched = true;
                    continue;
                }
                // Đường lô không chạy được (CPU, model khác): từng token như cũ.
                batch = 1;
            }
            dec.step_token(prompt[at], false)?;
            timing.prefill_tokens += 1;
            at += 1;
            last_batched = false;
        }
        if timing.stopped {
            timing.prefill_secs = tick.elapsed().as_secs_f64();
            return Ok((out, timing));
        }
        if last_batched {
            dec.prefill_warm()?;
        }
        dec.gpu_memory_report("prefill_done");
    }
    // D4: bộ đếm MoE theo lớp chỉ tính phần decode.
    let layers = dec.config().block_count as usize;
    let _ = crate::exp::moe_layers_take(layers);
    timing.prefill_secs = tick.elapsed().as_secs_f64();
    let tick = std::time::Instant::now();
    let mut cur = *out.last().expect("ids không rỗng");
    #[cfg(windows)]
    let g4 = if request.use_gpu && !llmk_env::LOGITS_DUMP.is_set() && !llmk_env::PROFILE.on() {
        match llmk_env::GPU_G4.raw().as_deref() {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        }
    } else {
        0
    };
    #[cfg(windows)]
    let (mut prepared, mut attempts, mut hits) = (None, 0usize, 0usize);
    let mut spec = Speculation::new(if request.use_gpu {
        llmk_env::VERIFY
            .parse::<usize>()
            .unwrap_or(0)
            .min(VERIFY_MAX)
    } else {
        0
    });
    while timing.gen_tokens < request.max_new {
        let seen = dec.tokens_seen() as usize;
        if seen >= ctx {
            break;
        }
        if stop() {
            timing.stopped = true;
            break;
        }
        // D5: một lượt nạp `1 + draft` token và sinh từng ấy token, nên phải vừa cả phần
        // context còn lại lẫn số token còn được sinh.
        let room = (ctx - seen).min((request.max_new - timing.gen_tokens) as usize);
        let draft = spec.draft(&out, room - 1);
        if !draft.is_empty() {
            let ids = dec.generate_verified(cur, &draft)?;
            spec.note(draft.len(), ids.len() - 1);
            for id in ids {
                out.push(id);
                cur = id;
                timing.gen_tokens += 1;
                if trace {
                    steps.push(tick.elapsed().as_secs_f64());
                }
            }
            continue;
        }
        #[cfg(windows)]
        let fast = if g4 > 0 {
            let draft = if g4 == 2
                && timing.gen_tokens + 1 < request.max_new
                && (dec.tokens_seen() as usize) + 1 < ctx
            {
                predict(&out)
            } else {
                None
            };
            let id = dec.generate_g4(cur, &mut prepared, draft)?;
            attempts += usize::from(draft.is_some());
            hits += usize::from(prepared.is_some());
            Some(id)
        } else {
            None
        };
        #[cfg(not(windows))]
        let fast: Option<u32> = None;
        let next = match fast {
            Some(id) => id,
            None => dec.step_token(cur, true)?.expect("generate phải trả token"),
        };
        spec.observe(&out, next);
        out.push(next);
        cur = next;
        timing.gen_tokens += 1;
        if trace {
            steps.push(tick.elapsed().as_secs_f64());
        }
    }
    timing.gen_secs = tick.elapsed().as_secs_f64();
    dec.gpu_memory_report("decode_done");
    if llmk_env::PROFILE.on() && timing.gen_tokens > 0 {
        // D4: trung bình mỗi token của từng lớp. `cpu` là expert trượt thật (tính trên CPU),
        // `copy` là expert chép lên card để dùng về sau; hai số độc lập.
        let per = f64::from(timing.gen_tokens);
        for (layer, row) in crate::exp::moe_layers_take(layers).iter().enumerate() {
            if row.iter().all(|&v| v == 0) {
                continue;
            }
            eprintln!(
                "LLMK_PROFILE moe_layer={layer} gpu_hit={:.2} cpu={:.2} copy={:.2} cpu_ms={:.3} copy_ms={:.3}",
                row[0] as f64 / per,
                row[1] as f64 / per,
                row[2] as f64 / per,
                row[3] as f64 / per / 1000.0,
                row[4] as f64 / per / 1000.0
            );
        }
    }
    if let Some(&first) = steps.first() {
        // TTFT includes model open and prefill. Percentiles exclude the first token.
        eprintln!(
            "LLMK_TIMING load_ms={:.3} prefill_ms={:.3} first_ms={:.3} ttft_ms={:.3}",
            load_secs * 1000.,
            timing.prefill_secs * 1000.,
            first * 1000.,
            (load_secs + timing.prefill_secs + first) * 1000.
        );
        if steps.len() > 1 {
            let mut ms: Vec<_> = steps.windows(2).map(|p| (p[1] - p[0]) * 1000.).collect();
            ms.sort_unstable_by(f64::total_cmp);
            let percentile = |p: usize| ms[(p * ms.len()).div_ceil(100) - 1];
            eprintln!(
                "LLMK_TIMING rest={} p50_ms={:.3} p95_ms={:.3}",
                ms.len(),
                percentile(50),
                percentile(95)
            );
        }
    }
    #[cfg(windows)]
    if g4 > 0 {
        eprintln!("LLMK_GPU_G4={g4} attempts={attempts} reused={hits}");
    }
    if spec.width > 0 {
        eprintln!(
            "LLMK_VERIFY={} passes={} drafted={} accepted={} partial_passes={}",
            spec.width, spec.passes, spec.drafted, spec.accepted, spec.rejected
        );
    }
    Ok((out, timing))
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmk_core::{GgmlType, TensorOut, write_gguf};

    fn toy_identity_gguf(path: &std::path::Path) {
        let mut emb = vec![0u8; 64];
        let mut out_w = vec![0u8; 64];
        for t in 0..4usize {
            let one = 1f32.to_le_bytes();
            emb[t * 16 + t * 4..t * 16 + t * 4 + 4].copy_from_slice(&one);
            out_w[t * 16 + t * 4..t * 16 + t * 4 + 4].copy_from_slice(&one);
        }
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 4],
                ty: GgmlType::F32,
                data: emb,
            },
            TensorOut {
                name: "output.weight".into(),
                dims: vec![4, 4],
                ty: GgmlType::F32,
                data: out_w,
            },
        ];
        let bytes = write_gguf(&[], &tensors).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn greedy_decode_appends_tokens() {
        let path =
            std::env::temp_dir().join(format!("llmk-decode-greedy-{}.gguf", std::process::id()));
        toy_identity_gguf(&path);
        let out = decode(DecodeRequest {
            model: &path,
            ids: &[1],
            ctx: 128,
            max_new: 2,
            ram_bytes: 64 * 1024,
            state_bytes: 0,
            use_gpu: false,
        })
        .unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], 1);
        assert_eq!(out[1], 1);
        assert_eq!(out[2], 1);
    }

    #[test]
    fn decode_respects_ram_budget_from_request() {
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 4],
                ty: GgmlType::F32,
                data: vec![0; 64],
            },
            TensorOut {
                name: "output.weight".into(),
                dims: vec![1000, 4],
                ty: GgmlType::F32,
                data: vec![0; 16_000],
            },
        ];
        let bytes = write_gguf(&[], &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-decode-ram-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let err = decode(DecodeRequest {
            model: &path,
            ids: &[0],
            ctx: 64,
            max_new: 1,
            ram_bytes: 1000,
            state_bytes: 0,
            use_gpu: false,
        })
        .unwrap_err();
        let _ = std::fs::remove_file(&path);
        match err {
            DecodeError::Decoder(DecoderError::Session(llmk_core::SessionError::CannotRun {
                ..
            })) => {}
            other => panic!("kỳ vọng CannotRun, gặp {other}"),
        }
    }
}

/// D5: số token đoán tối đa mỗi lượt. Lượt 16 token trở lên đi đường dense FP16 của prefill,
/// nên giữ lô dưới ngưỡng đó để lượt kiểm dùng đúng các kernel của decode.
const VERIFY_MAX: usize = 14;

/// D5: hậu tố khớp ngắn nhất được phép đoán nhiều token. Khớp 2–3 ID trong văn bản thường
/// hay rẽ sang hướng khác ngay token kế.
const VERIFY_MIN_MATCH: usize = 4;

/// D5: số token liên tiếp bộ đoán phải đúng trước khi được đoán trước. Văn bản thường có
/// đoạn chép lại dài 8–15 token rồi rẽ hướng (tên, mã, cụm từ); ngưỡng 16 bỏ qua các đoạn đó
/// và chỉ còn đoạn lặp thật. Ngưỡng 8 làm prompt ít lặp chậm đi 8%, xem docs/D5.md.
const VERIFY_MIN_STREAK: usize = 16;

/// D5: hậu tố khớp từ 32 token là model đang chép nguyên một đoạn của context. Khi đó chỉ cần
/// 2 token đúng liên tiếp và đoán luôn đủ độ rộng. Trên 10 chuỗi sinh từ prompt ít lặp luật
/// này không kích hoạt thêm lượt nào; trên prompt lặp nó bỏ được đoạn chờ đầu, xem docs/D5.md.
const VERIFY_LONG_MATCH: usize = 32;
const VERIFY_LONG_STREAK: usize = 2;

/// D5: khi nào thử đoán và đoán bao nhiêu token. Mỗi token sinh ra đều được so miễn phí với
/// token bộ đoán n-gram đưa ra trước đó; `streak` đếm số lần đúng liên tiếp. Đoán sai tốn
/// một lượt theo lô rồi một lượt nạp lại, nên chỉ đoán khi `streak` đạt ngưỡng, mỗi lượt
/// tối đa nửa `streak`, và về 0 ngay khi có token sai.
struct Speculation {
    width: usize,
    streak: usize,
    passes: u32,
    drafted: u32,
    accepted: u32,
    rejected: u32,
}

impl Speculation {
    fn new(width: usize) -> Self {
        Self {
            width,
            streak: 0,
            passes: 0,
            drafted: 0,
            accepted: 0,
            rejected: 0,
        }
    }

    fn draft(&self, history: &[u32], room: usize) -> Vec<u32> {
        let cap = self.width.min(room);
        if cap == 0 {
            return Vec::new();
        }
        let count = if self.streak >= VERIFY_LONG_STREAK && long_match(history) {
            cap
        } else if self.streak >= VERIFY_MIN_STREAK {
            cap.min(self.streak / 2)
        } else {
            0
        };
        if count == 0 {
            return Vec::new();
        }
        predict_many(history, count, VERIFY_MIN_MATCH)
    }

    /// Token `next` vừa sinh bằng một bước thường sau `history`.
    fn observe(&mut self, history: &[u32], next: u32) {
        if self.width == 0 {
            return;
        }
        if predict_many(history, 1, VERIFY_MIN_MATCH) == [next] {
            self.streak += 1;
        } else {
            self.streak = 0;
        }
    }

    fn note(&mut self, drafted: usize, accepted: usize) {
        self.passes += 1;
        self.drafted += drafted as u32;
        self.accepted += accepted as u32;
        if accepted == drafted {
            self.streak += accepted;
        } else {
            self.rejected += 1;
            self.streak = 0;
        }
    }
}

/// D5: tối đa `count` token tiếp theo sau lần xuất hiện gần nhất của hậu tố khớp dài nhất,
/// nếu hậu tố đó dài ít nhất `min_match`. Đoạn chép chạm cuối lịch sử thì chép tiếp từ chính
/// phần vừa đoán (chuỗi lặp theo chu kỳ).
fn predict_many(history: &[u32], count: usize, min_match: usize) -> Vec<u32> {
    let h = &history[history.len().saturating_sub(8192)..];
    let Some((end, len)) = longest_match(h) else {
        return Vec::new();
    };
    if len < min_match {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = end + i;
        out.push(if at < h.len() {
            h[at]
        } else {
            out[at - h.len()]
        });
    }
    out
}

/// D5: tại chỗ `predict_many` chép, hậu tố khớp có dài ít nhất `VERIFY_LONG_MATCH` token không.
fn long_match(history: &[u32]) -> bool {
    let h = &history[history.len().saturating_sub(8192)..];
    let Some((end, _)) = longest_match(h) else {
        return false;
    };
    h[..end]
        .iter()
        .rev()
        .zip(h.iter().rev())
        .take(VERIFY_LONG_MATCH)
        .take_while(|(a, b)| a == b)
        .count()
        >= VERIFY_LONG_MATCH
}

// Longest matching suffix, preferring the most recent continuation on ties.
#[cfg(any(windows, test))]
fn predict(history: &[u32]) -> Option<u32> {
    let h = &history[history.len().saturating_sub(8192)..];
    longest_match(h).map(|(end, _)| h[end])
}

/// Vị trí ngay sau lần khớp và độ dài khớp (2–16 ID) của hậu tố dài nhất.
fn longest_match(h: &[u32]) -> Option<(usize, usize)> {
    let mut best = 1;
    let mut token = None;
    for end in (2..h.len()).rev() {
        if end <= best {
            break;
        }
        if h[end - 1] != h[h.len() - 1] {
            continue;
        }
        let len = h[..end]
            .iter()
            .rev()
            .zip(h.iter().rev())
            .take(16)
            .take_while(|(a, b)| a == b)
            .count();
        if len > best {
            best = len;
            token = Some((end, len));
            if best == 16 {
                break;
            }
        }
    }
    token
}

#[test]
fn predict_many_copies_after_longest_match() {
    let h = [1, 2, 3, 4, 5, 6, 7, 9, 1, 2, 3, 4, 5];
    assert_eq!(predict_many(&h, 3, 4), [6, 7, 9]);
    assert_eq!(predict_many(&h, 3, 6), []);
    assert_eq!(predict_many(&[1, 2, 3], 2, 2), []);
    // Chu kỳ 3 lặp tới cuối lịch sử: đoạn chép đi tiếp qua chính phần vừa đoán.
    let periodic = [7, 8, 9, 7, 8, 9, 7, 8, 9];
    assert_eq!(predict_many(&periodic, 5, 4), [7, 8, 9, 7, 8]);
    assert_eq!(predict(&periodic), Some(7));
}

#[test]
fn speculation_waits_for_a_streak_and_resets_on_a_miss() {
    // Chu kỳ 6: bộ đoán đúng mọi token sau chu kỳ đầu.
    let mut h: Vec<u32> = (0..12).map(|i| i % 6).collect();
    let mut spec = Speculation::new(14);
    assert_eq!(spec.draft(&h, 8), []);
    for _ in 0..VERIFY_MIN_STREAK {
        let next = h[h.len() - 6];
        spec.observe(&h, next);
        h.push(next);
    }
    assert_eq!(spec.streak, VERIFY_MIN_STREAK);
    // Mỗi lượt đoán tối đa nửa chuỗi đúng, trong phần context và `max_new` còn lại.
    let next: Vec<u32> = (0..14).map(|i| h[h.len() - 6 + i % 6]).collect();
    assert_eq!(spec.draft(&h, 14), next[..VERIFY_MIN_STREAK / 2]);
    assert_eq!(spec.draft(&h, 2), next[..2]);
    assert_eq!(spec.draft(&h, 0), []);
    spec.note(8, 8);
    assert_eq!(spec.streak, VERIFY_MIN_STREAK + 8);
    assert_eq!(spec.draft(&h, 14).len(), (VERIFY_MIN_STREAK + 8) / 2);
    spec.note(12, 12);
    assert_eq!(spec.draft(&h, 99), next);
    // Sai giữa lượt hay sai ở bước thường đều đưa về 0.
    spec.note(6, 3);
    assert_eq!((spec.streak, spec.rejected), (0, 1));
    assert_eq!(spec.draft(&h, 14), []);
    spec.observe(&h, h[h.len() - 6]);
    assert_eq!(spec.streak, 1);
    spec.observe(&h, 99);
    assert_eq!(spec.streak, 0);
    let mut off = Speculation::new(0);
    off.observe(&h, h[h.len() - 6]);
    assert_eq!(off.streak, 0);
}

#[test]
fn speculation_drafts_early_on_a_long_copy() {
    // 40 token khác nhau rồi chép lại 34 token đầu: hậu tố khớp dài 34.
    let mut h: Vec<u32> = (0..40).collect();
    h.extend(0..34);
    assert!(long_match(&h));
    assert!(!long_match(&h[..40 + 31]));
    let mut spec = Speculation::new(14);
    assert_eq!(
        spec.draft(&h, 14),
        [],
        "chưa có token nào được bộ đoán xác nhận"
    );
    spec.streak = VERIFY_LONG_STREAK;
    assert_eq!(
        spec.draft(&h, 14),
        (34..40).chain(0..8).collect::<Vec<u32>>()
    );
    assert_eq!(spec.draft(&h, 3), [34, 35, 36]);
    // Khớp ngắn hơn ngưỡng thì vẫn phải đợi đủ `VERIFY_MIN_STREAK`.
    assert_eq!(spec.draft(&h[..40 + 31], 14), []);
}

#[test]
fn draft_matches_longest_recent_suffix() {
    assert_eq!(predict(&[]), None);
    assert_eq!(predict(&[1, 2, 1]), None);
    assert_eq!(predict(&[1, 1, 1]), Some(1));
    assert_eq!(predict(&[1, 2, 3, 4, 2, 3, 5, 1, 2, 3]), Some(4));
    assert_eq!(predict(&[1, 2, 3, 1, 2, 4, 1, 2]), Some(4));
}
