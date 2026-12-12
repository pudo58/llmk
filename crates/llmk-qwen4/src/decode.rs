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
    if let Some(v) = std::env::var("LLMK_PREFILL_TAIL")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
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
    parse_prefill_batch(std::env::var("LLMK_PREFILL_BATCH").ok().as_deref())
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
    let ctx = usize::try_from(request.ctx).unwrap_or(usize::MAX);
    let mut timing = DecodeTiming::default();
    if request.ids.is_empty() {
        return Ok((Vec::new(), timing));
    }
    if request.ids.len() > ctx {
        return Err(DecodeError::Decoder(crate::decoder::DecoderError::Layout(
            "prompt dài hơn ctx".into(),
        )));
    }

    let mut dec = GreedyDecoder::open_mode(
        request.model,
        request.ram_bytes,
        request.state_bytes,
        request.use_gpu,
    )?;
    let mut out = request.ids.to_vec();
    let tick = std::time::Instant::now();
    if out.len() > 1 {
        let prompt = &out[..out.len() - 1];
        let mut batch = prefill_batch();
        let tail = prefill_tail_for(&dec);
        // Đuôi prompt nạp từng token: cache RAM/VRAM về lại thứ tự "theo token" trước decode.
        let batched_end = if batch > 1 {
            prompt.len().saturating_sub(tail)
        } else {
            0
        };
        let mut at = 0;
        let mut last_batched = false;
        while at < prompt.len() {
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
        if last_batched {
            dec.prefill_warm()?;
        }
    }
    timing.prefill_secs = tick.elapsed().as_secs_f64();
    let tick = std::time::Instant::now();
    let mut cur = *out.last().expect("ids không rỗng");
    for _ in 0..request.max_new {
        if dec.tokens_seen() as usize >= ctx {
            break;
        }
        let next = dec.step_token(cur, true)?.expect("generate phải trả token");
        out.push(next);
        cur = next;
        timing.gen_tokens += 1;
    }
    timing.gen_secs = tick.elapsed().as_secs_f64();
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
