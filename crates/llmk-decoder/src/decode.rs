use std::fmt;
use std::fs::File;
use std::path::Path;

use crate::decoder::{DecoderError, GreedyDecoder};
pub use llmk_consts::decoder::decode::{
    PREFILL_BATCH_DEFAULT, PREFILL_TAIL_DEFAULT, PREFILL_TAIL_SMALL_RAM,
};
use llmk_consts::decoder::decode::{VERIFY_AUTO, VERIFY_MAX, VERIFY_MIN_MATCH, VERIFY_MIN_STREAK};

mod speculation;
use speculation::*;
mod watch;
pub use watch::{Finish, Watch};

pub struct DecodeRequest<'a> {
    pub model: &'a Path,
    pub ids: &'a [u32],
    pub ctx: u32,
    pub max_new: u32,
    pub ram_bytes: u64,
    pub state_bytes: u64,
    pub use_gpu: bool,
    /// Nạp hết model rồi mới đọc prompt, để thời gian đo không lẫn thời gian nạp.
    pub wait_load: bool,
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
    pub finish: Finish,
    /// Lúc bắt đầu đọc prompt model còn đang nạp, nên thời gian ở trên gồm cả lúc đợi expert.
    pub loading: bool,
}

/// Teacher-force prompt, rồi greedy `max_new` token (mốc 7).
pub fn decode(request: DecodeRequest<'_>) -> Result<Vec<u32>, DecodeError> {
    decode_timed(request).map(|(ids, _)| ids)
}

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
    let watch = Watch {
        stop: &|| false,
        token: &mut |_| true,
    };
    decode_watched(request, None, watch)
}

/// Với chuỗi ép, vẫn tính logits từng bước nhưng trả về prompt nối với chuỗi ép.
/// ID ép thứ i chỉ làm đầu vào sau khi đã tính logits bước i.
pub fn decode_watched(
    request: DecodeRequest<'_>,
    forced: Option<&[u32]>,
    watch: Watch<'_>,
) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
    if let Some(ids) = forced {
        check_forced(request.ids.len(), request.ctx, request.max_new, ids)?;
    }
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
    if request.wait_load {
        dec.runtime.finish_load(&dec.model)?;
    }
    let load_secs = open.elapsed().as_secs_f64();
    if let Some(ids) = forced {
        check_vocab(ids, dec.config().vocab, "ép")?;
    }
    let turn = Turn {
        forced,
        dump: None,
        ids: request.ids,
        ctx: request.ctx,
        max_new: request.max_new,
        use_gpu: request.use_gpu,
    };
    run_on(&mut dec, &turn, load_secs, watch)
}

fn check_vocab(ids: &[u32], vocab: usize, source: &str) -> Result<(), DecodeError> {
    if let Some(&id) = ids.iter().find(|&&id| id as usize >= vocab) {
        return Err(DecoderError::Layout(format!("ID {source} {id} vượt vocab {vocab}")).into());
    }
    Ok(())
}

fn with_new_dump<T>(
    path: &Path,
    run: impl FnOnce(&File) -> Result<T, DecodeError>,
) -> Result<T, DecodeError> {
    let file = File::create_new(path)
        .map_err(|e| DecoderError::Layout(format!("{}: {e}", path.display())))?;
    let result = run(&file);
    drop(file);
    if let Err(err) = &result
        && let Err(cleanup) = std::fs::remove_file(path)
    {
        return Err(DecoderError::Layout(format!(
            "{err}, không xóa được dump dở {}: {cleanup}",
            path.display()
        ))
        .into());
    }
    result
}

fn check_forced(prompt: usize, ctx: u32, max_new: u32, ids: &[u32]) -> Result<(), DecodeError> {
    if ids.is_empty() || ids.len() != max_new as usize {
        return Err(
            DecoderError::Layout(format!("cần đúng {max_new} ID ép, nhận {}", ids.len())).into(),
        );
    }
    // Bước đầu lấy ID cuối prompt. ID ép cuối không cần nạp lại.
    if prompt == 0 || (prompt - 1).saturating_add(ids.len()) > ctx as usize {
        return Err(
            DecoderError::Layout("prompt rỗng hoặc ctx không đủ cho chuỗi ép".into()).into(),
        );
    }
    Ok(())
}

fn select_next(forced: Option<&[u32]>, step: u32, greedy: u32) -> u32 {
    forced.map_or(greedy, |ids| ids[step as usize])
}

#[test]
fn teacher_forcing_validates_length_and_uses_current_step_after_divergence() {
    let ids = [9, 4, 7];
    assert!(check_forced(2, 4, 3, &ids).is_ok());
    assert!(check_forced(2, 3, 3, &ids).is_err());
    assert!(check_forced(0, 4, 3, &ids).is_err());
    assert!(check_forced(1, 4, 2, &ids).is_err());
    assert!(check_forced(1, 4, 4, &ids).is_err());
    assert!(check_forced(1, 4, 0, &[]).is_err());
    assert_eq!(select_next(None, 0, 42), 42);
    assert_eq!(select_next(Some(&ids), 0, 42), 9);
    assert_eq!(select_next(Some(&ids), 1, 42), 4);
    assert_eq!(select_next(Some(&ids), 2, 42), 7);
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

    /// Prefill `ids` rồi sinh tối đa `max_new` token, `timing.finish` cho biết vì sao dừng.
    /// Lỗi hay dừng giữa chừng không ảnh hưởng yêu cầu sau, trừ khi `needs_reopen`.
    pub fn run(
        &mut self,
        ids: &[u32],
        ctx: u32,
        max_new: u32,
        watch: Watch<'_>,
    ) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
        if ids.is_empty() {
            return Ok((Vec::new(), DecodeTiming::default()));
        }
        check_ctx(ids, ctx)?;
        self.begin(true)?;
        let turn = Turn {
            forced: None,
            dump: None,
            ids,
            ctx,
            max_new,
            use_gpu: self.use_gpu,
        };
        run_on(&mut self.dec, &turn, 0.0, watch)
    }

    /// Đợi model nạp hết vào RAM rồi ghim. Không gọi thì mỗi yêu cầu tự đợi phần nó cần.
    pub fn finish_load(&mut self) -> Result<(), DecodeError> {
        Ok(self.dec.runtime.finish_load(&self.dec.model)?)
    }

    /// Gọi lúc rảnh giữa hai yêu cầu: model đã nạp xong thì ghim RAM cho các yêu cầu sau, còn đang
    /// nạp thì không làm gì và trả `false`.
    pub fn settle(&mut self) -> Result<bool, DecodeError> {
        if self.dec.runtime.loading() {
            return Ok(false);
        }
        self.finish_load()?;
        Ok(true)
    }

    /// Runtime GPU đã hỏng: mọi lượt chạy sau đều lỗi, phải mở lại model.
    pub fn needs_reopen(&mut self) -> bool {
        self.dec.runtime.needs_reopen()
    }

    fn begin(&mut self, keep_experts: bool) -> Result<(), DecodeError> {
        if self.used {
            self.dec.reset_with_cache(keep_experts)?;
        }
        self.used = true;
        Ok(())
    }

    /// Một mục cổng KL. Ghi đúng một hàng logits trước mỗi ID ép vào tệp mới.
    /// Mặc định phía CLI bỏ cache expert động, giữ nguyên trọng số đã preload.
    pub fn run_gate(
        &mut self,
        ids: &[u32],
        ctx: u32,
        max_new: u32,
        forced: &[u32],
        path: &Path,
        keep_experts: bool,
    ) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
        check_forced(ids.len(), ctx, max_new, forced)?;
        let vocab = self.dec.config().vocab;
        check_vocab(ids, vocab, "prompt")?;
        check_vocab(forced, vocab, "ép")?;
        self.begin(keep_experts)?;
        with_new_dump(path, |file| {
            let turn = Turn {
                ids,
                ctx,
                max_new,
                forced: Some(forced),
                dump: Some(file),
                use_gpu: self.use_gpu,
            };
            let watch = Watch {
                stop: &|| false,
                token: &mut |_| true,
            };
            run_on(&mut self.dec, &turn, 0.0, watch)
        })
    }

    /// Bộ nhớ GPU của decoder, `None` khi chạy CPU.
    pub fn gpu_memory(&mut self) -> Option<crate::gpu::GpuMemory> {
        self.dec.gpu_memory()
    }
}

struct Turn<'a> {
    forced: Option<&'a [u32]>,
    dump: Option<&'a File>,
    ids: &'a [u32],
    ctx: u32,
    max_new: u32,
    use_gpu: bool,
}

fn run_on(
    dec: &mut GreedyDecoder,
    request: &Turn<'_>,
    load_secs: f64,
    watch: Watch<'_>,
) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
    let Watch { stop, token } = watch;
    let ctx = usize::try_from(request.ctx).unwrap_or(usize::MAX);
    let mut timing = DecodeTiming {
        loading: dec.runtime.loading(),
        ..DecodeTiming::default()
    };
    let trace = llmk_env::TIMING.on();
    let mut steps = Vec::new();
    let mut out = request.ids.to_vec();
    if llmk_env::PROFILE.on() {
        dec.begin_prefill_profile();
    }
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
                timing.finish = Finish::Stopped;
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
                if dec.prefill_batch_inner(&prompt[at..at + take], at + take == prompt.len())? {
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
        if timing.finish == Finish::Stopped {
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
    let auto = if dec.runtime.prefers_drafts(&dec.model) {
        VERIFY_AUTO
    } else {
        0
    };
    let mut spec = Speculation::for_turn(request, dec.config().vocab, auto)?;
    let mut routes = crate::exp::RouteTrace::open(request.use_gpu)?;
    let tick = std::time::Instant::now();
    let mut cur = *out.last().expect("ids không rỗng");
    #[cfg(any(windows, target_os = "linux"))]
    let g4 = if request.forced.is_none()
        && request.use_gpu
        && !llmk_env::LOGITS_DUMP.is_set()
        && !llmk_env::PROFILE.on()
    {
        u8::from(llmk_env::GPU_G4.parse::<u64>().unwrap_or(1) != 0)
    } else {
        0
    };
    'turn: while timing.gen_tokens < request.max_new {
        let seen = dec.tokens_seen() as usize;
        if seen >= ctx {
            timing.finish = Finish::Ctx;
            break;
        }
        if stop() {
            timing.finish = Finish::Stopped;
            break;
        }
        // D5: một lượt nạp `1 + draft` token và sinh từng ấy token, nên phải vừa cả phần
        // context còn lại lẫn số token còn được sinh.
        let room = (ctx - seen).min((request.max_new - timing.gen_tokens) as usize);
        let draft = spec.draft(&out, room - 1);
        if !draft.is_empty() {
            let ids = dec.generate_verified(cur, &draft)?;
            if let Some(log) = &mut routes {
                log.commit(timing.gen_tokens, ids.len())?;
            }
            spec.note(draft.len(), ids.len() - 1);
            for id in ids {
                out.push(id);
                cur = id;
                timing.gen_tokens += 1;
                if trace {
                    steps.push(tick.elapsed().as_secs_f64());
                }
                if !token(id) {
                    timing.finish = Finish::End;
                    break 'turn;
                }
            }
            continue;
        }
        #[cfg(any(windows, target_os = "linux"))]
        let fast = if g4 > 0 {
            Some(dec.generate_g4(cur)?)
        } else {
            None
        };
        #[cfg(not(any(windows, target_os = "linux")))]
        let fast: Option<u32> = None;
        let next = match fast {
            Some(id) => id,
            None => dec
                .step_with_dump(cur, true, request.dump)?
                .expect("generate phải trả token"),
        };
        let next = select_next(request.forced, timing.gen_tokens, next);
        if let Some(log) = &mut routes {
            log.commit(timing.gen_tokens, 1)?;
        }
        spec.observe(&out, next);
        out.push(next);
        cur = next;
        timing.gen_tokens += 1;
        if trace {
            steps.push(tick.elapsed().as_secs_f64());
        }
        if !token(next) {
            timing.finish = Finish::End;
            break;
        }
    }
    timing.gen_secs = tick.elapsed().as_secs_f64();
    if let Some(log) = routes {
        log.finish()?;
    }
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
    if spec.width > 0 && (trace || llmk_env::VERIFY.is_set()) {
        eprintln!(
            "LLMK_VERIFY={} passes={} drafted={} accepted={} partial_passes={}",
            spec.width, spec.passes, spec.drafted, spec.accepted, spec.rejected
        );
    }
    Ok((out, timing))
}

#[cfg(test)]
mod tests;
