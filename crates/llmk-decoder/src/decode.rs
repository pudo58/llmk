use std::fmt;
use std::fs::File;
use std::path::Path;

use crate::decoder::{
    DecoderError, Dice, Draw, GreedyDecoder, MakeWay, ReadKnown, Resume, Sampling, Swap, WriteSure,
    again,
};
use llmk_consts::decoder::decode::{
    FEW_LOT, FEW_LOT_MIN, LONG_GAP, MARK_GAP, MUST_MAX, PREFIX_MIN, STEP_MAX, VERIFY_AUTO,
    VERIFY_MAX, VERIFY_MIN_MATCH, VERIFY_MIN_STREAK,
};
pub use llmk_consts::decoder::decode::{
    PREFILL_BATCH_DEFAULT, PREFILL_TAIL_DEFAULT, PREFILL_TAIL_SMALL_RAM,
};

use llmk_consts::decoder::gpu::split::LOT_MIN;

mod habit;
mod library;
mod session;
pub use session::DecodeSession;
mod speculation;
use speculation::*;
mod talk;
pub use talk::{Marks, Talk, Talks};
mod watch;
pub use watch::{Finish, Watch};
mod writing;
use writing::Writing;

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
    /// Token của prompt phải đọc, không gồm phần còn giữ từ yêu cầu trước.
    pub prefill_tokens: u32,
    /// Token đầu prompt còn giữ từ yêu cầu trước (`DecodeSession::run_next`).
    pub kept_tokens: u32,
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

fn prefill_tail_for(dec: &mut GreedyDecoder) -> usize {
    if let Some(v) = llmk_env::PREFILL_TAIL.parse::<usize>() {
        return v;
    }
    if crate::decoder::keeps_hot(dec) || crate::decoder::keeps_experts(dec) {
        return PREFILL_TAIL_DEFAULT;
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
        mold: None,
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
        check_vocab(ids, dec.config().vocab, llmk_env::tr!("ép", "forced"))?;
    }
    let turn = Turn {
        forced,
        dump: None,
        ids: request.ids,
        ctx: request.ctx,
        max_new: request.max_new,
        use_gpu: request.use_gpu,
        marks: Marks::default(),
        sampling: None,
    };
    run_on(&mut dec, &turn, load_secs, watch)
}

fn check_vocab(ids: &[u32], vocab: usize, source: &str) -> Result<(), DecodeError> {
    if let Some(&id) = ids.iter().find(|&&id| id as usize >= vocab) {
        return Err(DecoderError::Layout(llmk_env::text!(
            "ID {source} {id} vượt vocab {vocab}",
            "{source} ID {id} exceeds vocab {vocab}"
        ))
        .into());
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
        return Err(DecoderError::Layout(llmk_env::text!(
            "{err}, không xóa được dump dở {}: {cleanup}",
            "{err}, cannot delete the partial dump {}: {cleanup}",
            path.display()
        ))
        .into());
    }
    result
}

fn check_forced(prompt: usize, ctx: u32, max_new: u32, ids: &[u32]) -> Result<(), DecodeError> {
    if ids.is_empty() || ids.len() != max_new as usize {
        return Err(DecoderError::Layout(llmk_env::text!(
            "cần đúng {max_new} ID ép, nhận {}",
            "needs exactly {max_new} forced IDs, got {}",
            ids.len()
        ))
        .into());
    }
    // Bước đầu lấy ID cuối prompt. ID ép cuối không cần nạp lại.
    if prompt == 0 || (prompt - 1).saturating_add(ids.len()) > ctx as usize {
        return Err(DecoderError::Layout(
            llmk_env::tr!(
                "prompt rỗng hoặc ctx không đủ cho chuỗi ép",
                "empty prompt or ctx too small for the forced sequence"
            )
            .into(),
        )
        .into());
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
            llmk_env::tr!("prompt dài hơn ctx", "prompt is longer than ctx").into(),
        )));
    }
    Ok(())
}

struct Turn<'a> {
    forced: Option<&'a [u32]>,
    dump: Option<&'a File>,
    ids: &'a [u32],
    ctx: u32,
    max_new: u32,
    use_gpu: bool,
    marks: Marks,
    /// `None`: luôn lấy token điểm cao nhất.
    sampling: Option<Sampling>,
}

/// Nối tiếp chừng này token trở xuống thì đọc từng token. Model FFN thường trên card không có expert để giữ, nên
/// chuyển sang lô ngay khi lô chạy được.
fn step_max(dec: &GreedyDecoder) -> usize {
    if crate::decoder::plain_on_card(dec) {
        LOT_MIN - 1
    } else {
        STEP_MAX
    }
}

/// Nạp phần `prompt` mà chuỗi chưa có. `single`: từng token một, không đụng tới expert đang nằm trên
/// card. Nối tiếp vài token (`step_max`) cũng không đụng tới: đi theo lô tiếp sức `FEW_LOT` token khi
/// card có đường đó, còn lại từng token. Trả `false` khi `stop` yêu cầu dừng.
fn feed(
    dec: &mut GreedyDecoder,
    prompt: &[u32],
    ctx: usize,
    single: bool,
    stop: &dyn Fn() -> bool,
    timing: &mut DecodeTiming,
) -> Result<bool, DecodeError> {
    let mut at = dec.tokens_seen() as usize;
    let few = at > 0 && prompt.len().saturating_sub(at) <= step_max(dec);
    let mut batch = if single || few { 1 } else { prefill_batch() };
    let wide = dec.plan_read(prompt.len());
    if batch == PREFILL_BATCH_DEFAULT && !llmk_env::PREFILL_BATCH.is_set() {
        batch = wide.unwrap_or(batch);
    }
    // Lô cuối ngắn vẫn tốn gần như một lô đủ (chép lại expert, giải lại trọng số): gộp vào lô trước.
    let joins = batch > 1 && !llmk_env::PREFILL_BATCH.is_set() && crate::decoder::joins_tail(dec);
    let slack = if joins { batch / 4 } else { 0 };
    let tail = prefill_tail_for(dec);
    // Đuôi prompt nạp từng token: cache RAM/VRAM về lại thứ tự "theo token" trước decode.
    let batched_end = if batch > 1 {
        prompt.len().saturating_sub(tail)
    } else {
        0
    };
    if at > 0 && at < prompt.len() {
        if batch > 1 {
            *dec.cold() = false;
            dec.open_batch()?;
        } else if std::mem::take(dec.cold()) {
            dec.prefill_warm()?;
        }
    }
    let mut last_batched = false;
    let mut lots = few && !single;
    while at < prompt.len() {
        if stop() {
            *dec.cold() |= last_batched;
            return Ok(false);
        }
        dec.make_way()?;
        if at >= batched_end {
            batch = 1;
        }
        let room = ctx.saturating_sub(dec.tokens_seen() as usize);
        if room == 0 {
            break;
        }
        let left = batched_end.saturating_sub(at);
        let mut take = if left <= batch + slack { left } else { batch }.min(room);
        if slack == 0 && take > LONG_GAP && at + take == prompt.len() {
            // Lô lớn chừa đuôi tối đa `LONG_GAP` token, để mốc dưới đây sát cuối tài liệu.
            take = (take - 1) / LONG_GAP * LONG_GAP;
        }
        if take > 1 {
            if dec.prefill_batch_inner(&prompt[at..at + take], at + take == prompt.len())? {
                timing.prefill_tokens += take as u32;
                at += take;
                last_batched = true;
                let last = at < prompt.len() && prompt.len() - at <= batch.min(LONG_GAP);
                if last && at >= dec.last_mark() + LONG_GAP {
                    dec.mark_turn(false)?;
                }
                continue;
            }
            // Đường lô không chạy được (CPU, model khác): từng token như cũ.
            batch = 1;
        }
        let lot = FEW_LOT.min(prompt.len() - at).min(room);
        if lots && lot >= FEW_LOT_MIN {
            // Lô tiếp sức trùng bit với từng token. Không chạy được một lần thì thôi hẳn.
            lots = dec.read_lot(&prompt[at..at + lot])?;
            if lots {
                timing.prefill_tokens += lot as u32;
                at += lot;
                last_batched = false;
                continue;
            }
        }
        dec.step_token(prompt[at], false)?;
        timing.prefill_tokens += 1;
        at += 1;
        last_batched = false;
    }
    if last_batched {
        *dec.cold() = false;
        dec.prefill_warm()?;
    }
    Ok(true)
}

fn run_on(
    dec: &mut GreedyDecoder,
    request: &Turn<'_>,
    load_secs: f64,
    mut watch: Watch<'_>,
) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
    let mut writing = Writing::begin(dec, request, watch.stop)?;
    writing.run(dec, request, &mut watch, u32::MAX)?;
    writing.end(dec, load_secs)
}

#[cfg(test)]
mod ram_tests;
#[cfg(test)]
mod resume_tests;
#[cfg(test)]
mod tests;
