//! Phần model của decoder: chọn token, chiếu đầu ra, LM head, đọc tensor và dump logits.

use super::*;

/// Số luồng decode: `LLMK_THREADS` nếu đặt, không thì 3/4 số luồng logic.
/// Worker quay chờ giữa các GEMV; để trống vài luồng logic thì luồng gọi không phải chia
/// nhân với một worker đang quay. Trên i5-13400F (16 luồng), 12 nhanh hơn 16 khoảng 15%.
pub(super) fn decode_threads() -> usize {
    llmk_env::THREADS
        .parse::<usize>()
        .filter(|n| *n > 0)
        .unwrap_or_else(|| {
            let logical = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            (logical * 3 / 4).max(1)
        })
}

pub(super) fn profile_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PROFILE.on())
}

pub(super) fn run_group_stack(
    session: &mut Session,
    group: &mut BlockGroupRunner,
    cfg: &QwenStackConfig,
    token_id: u32,
    embed: &[f32],
) -> Result<Vec<f32>, DecoderError> {
    let ngram = group.ngram_name.as_deref().or(cfg.ngram_tensor.as_deref());
    let loops = group.num_groups.max(1);
    let mut h = embed.to_vec();
    let use_moe = group.moe_bind.is_some()
        && group.moe_ty.is_some()
        && block_group_moe_enabled(session.index());
    for g in 0..loops {
        let reset = g == 0;
        if reset {
            crate::block_group::block_group_reset_from_embedding(&mut group.state, embed);
        }
        let heap = group.heap_at(g).clone();
        let dn = heap.deltanet_params();
        let params = heap.params_with(&dn);
        let moe_session = if use_moe {
            group.moe_bind.map(|mut bind| {
                bind.group_index = g;
                bind.ty = group.moe_ty.unwrap_or(bind.ty);
                bind
            })
        } else {
            None
        };
        let _trace = block_group_step(
            &params,
            &mut group.state,
            Some(session),
            ngram,
            token_id,
            if reset { embed } else { &h },
            &mut group.moe_logits,
            &mut group.moe_scratch,
            reset,
            moe_session,
        )?;
        h = merged_hidden_from_branches(&group.state);
    }
    Ok(h)
}

pub fn argmax_greedy(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

pub(super) fn lm_head_dims(
    cfg: &QwenStackConfig,
    dims: &[u64],
) -> Result<(usize, usize), DecoderError> {
    if dims.len() >= 2 {
        let a = usize::try_from(dims[0]).map_err(|_| DecoderError::Layout("lm rows".into()))?;
        let b = usize::try_from(dims[1]).map_err(|_| DecoderError::Layout("lm cols".into()))?;
        if b == cfg.hidden && a == cfg.vocab {
            return Ok((a, b));
        }
        if a == cfg.hidden && b == cfg.vocab {
            return Ok((b, a));
        }
    }
    if dims.len() == 1 {
        let n = usize::try_from(dims[0]).map_err(|_| DecoderError::Layout("lm vec".into()))?;
        if n == cfg.vocab * cfg.hidden {
            return Ok((cfg.vocab, cfg.hidden));
        }
    }
    Err(DecoderError::Layout(
        llmk_env::tr!(
            "output.weight không khớp [vocab, hidden]",
            "output.weight does not match [vocab, hidden]"
        )
        .into(),
    ))
}

pub(super) fn validate_output_bytes(
    ty: GgmlType,
    nbytes: u64,
    rows: usize,
    cols: usize,
) -> Result<(), DecoderError> {
    let need = lm_weight_bytes(ty, rows, cols)?;
    if nbytes != need as u64 {
        return Err(DecoderError::Layout(format!(
            "output.weight nbytes {nbytes} != {need}"
        )));
    }
    Ok(())
}

pub(super) fn lm_weight_bytes(
    ty: GgmlType,
    rows: usize,
    cols: usize,
) -> Result<usize, DecoderError> {
    match ty {
        GgmlType::F32 => Ok(rows * cols * 4),
        GgmlType::BF16 => Ok(rows * cols * 2),
        GgmlType::Q8_0 => Ok(rows * (cols / 32 * 34).max(34)),
        GgmlType::Q5_0 if cols.is_multiple_of(32) => Ok(rows * (cols / 32 * 22)),
        GgmlType::Q4K if cols.is_multiple_of(256) => Ok(rows * (cols / 256 * 144)),
        // `output.weight` của file Q4_K_M thường là Q6_K.
        GgmlType::Q6K if cols.is_multiple_of(256) => Ok(rows * (cols / 256 * 210)),
        _ => Err(DecoderError::Layout(llmk_env::text!(
            "{ty:?} chưa hỗ trợ LM head",
            "{ty:?} is not supported for the LM head yet"
        ))),
    }
}

pub(super) fn read_f32_tensor(session: &Session, name: &str) -> Result<Vec<f32>, DecoderError> {
    let bytes = session.resident_tensor(name)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(DecoderError::Layout(llmk_env::text!(
            "{name} không phải F32",
            "{name} is not F32"
        )));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// Bước 6: `LLMK_LOGITS_DUMP=<file>` ghi logits f32 (little-endian) của mỗi bước sinh nối tiếp
/// vào file, để `ref/check.py` so hai bản.
pub(super) fn dump_logits(logits: &[f32]) -> Result<(), DecoderError> {
    let Some(path) = llmk_env::LOGITS_DUMP.os() else {
        return Ok(());
    };
    append_logits(Path::new(&path), logits)
}

pub(super) fn write_logits(file: &mut impl std::io::Write, logits: &[f32]) -> std::io::Result<()> {
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    file.write_all(&bytes)
}

pub(super) fn append_logits(path: &Path, logits: &[f32]) -> Result<(), DecoderError> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| write_logits(&mut file, logits))
        .map_err(|err| DecoderError::Layout(format!("LLMK_LOGITS_DUMP {}: {err}", path.display())))
}

pub(super) fn check_logits(logits: &[f32]) -> Result<(), DecoderError> {
    if logits.iter().any(|v| v.is_nan()) {
        return Err(DecoderError::Layout(
            llmk_env::tr!(
                "logits có NaN: trọng số hỏng hoặc phép tính trước đó bị tràn",
                "logits contain NaN: broken weights or an earlier computation overflowed"
            )
            .into(),
        ));
    }
    Ok(())
}

impl DecoderModel {
    pub(super) fn select(
        &self,
        hidden: &[f32],
        dump: Option<&std::fs::File>,
    ) -> Result<u32, DecoderError> {
        let logits = self.lm_head(hidden)?;
        if let Some(mut file) = dump {
            write_logits(&mut file, &logits).map_err(|e| {
                DecoderError::Layout(llmk_env::text!("ghi logits: {e}", "writing logits: {e}"))
            })?;
        } else {
            dump_logits(&logits)?;
        }
        check_logits(&logits)?;
        let best = argmax_greedy(&logits);
        if profile_enabled() {
            let top = logits[best as usize];
            let (second, second_v) = logits
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != best as usize)
                .fold((0usize, f32::NEG_INFINITY), |acc, (i, v)| {
                    if *v > acc.1 { (i, *v) } else { acc }
                });
            eprintln!(
                "LLMK_PROFILE top1={best} logit={top:.5} top2={second} logit={second_v:.5} gap={:.5}",
                top - second_v
            );
        }
        Ok(best)
    }

    /// D5: token greedy của từng hàng `hiddens`. LM head Q4_K/Q6_K trên card chạy một GEMM
    /// cho cả loạt (từng hàng trùng bit với GEMV đơn); trường hợp khác gọi `select` từng hàng.
    pub(super) fn select_many(&self, hiddens: &[Vec<f32>]) -> Result<Vec<u32>, DecoderError> {
        let each = |this: &Self| hiddens.iter().map(|h| this.select(h, None)).collect();
        if hiddens.len() < 2 || llmk_env::LOGITS_DUMP.is_set() {
            return each(self);
        }
        let mut xs = Vec::with_capacity(hiddens.len() * self.output_cols);
        for hidden in hiddens {
            xs.extend_from_slice(&self.normalize_output(hidden)?);
        }
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(ids) = crate::gpu::try_greedy_many(
            &self.session,
            self.output,
            self.output_rows,
            self.output_cols,
            &xs,
        )? {
            return Ok(ids);
        }
        each(self)
    }

    pub(super) fn forward_token(
        &mut self,
        seq: &mut Sequence,
        token_id: u32,
    ) -> Result<Vec<f32>, DecoderError> {
        if token_id as usize >= self.cfg.vocab {
            return Err(DecoderError::Layout(llmk_env::text!(
                "token {token_id} vượt vocab {}",
                "token {token_id} exceeds vocab {}",
                self.cfg.vocab
            )));
        }
        let profile = profile_enabled();
        let tick = profile.then(std::time::Instant::now);
        let mut embed = vec![0f32; self.cfg.hidden];
        gather_bound(
            &mut self.session,
            self.embed,
            token_id,
            self.cfg.hidden,
            &mut embed,
        )?;
        if let Some(tick) = tick {
            eprintln!(
                "LLMK_PROFILE embed_ms={:.1}",
                tick.elapsed().as_secs_f64() * 1000.0
            );
        }

        let hidden = if let Some(exp) = &self.exp {
            exp.step_embed(
                seq.exp.as_mut().expect("qwen4exp"),
                &mut self.session,
                &embed,
                token_id,
            )
            .map_err(|err| DecoderError::Layout(err.to_string()))?
        } else if let Some(group) = &mut self.group {
            run_group_stack(&mut self.session, group, &self.cfg, token_id, &embed)?
        } else {
            embed
        };
        seq.tokens_seen += 1;
        Ok(hidden)
    }

    pub(super) fn normalize_output(&self, hidden: &[f32]) -> Result<Vec<f32>, DecoderError> {
        let mut normed = hidden.to_vec();
        if let Some(w) = &self.norm_weight {
            let mut tmp = vec![0f32; hidden.len()];
            rms_norm(hidden, w, 1e-6, &mut tmp)?;
            normed = tmp;
        }
        Ok(normed)
    }

    pub(super) fn lm_head(&self, hidden: &[f32]) -> Result<Vec<f32>, DecoderError> {
        let profile = profile_enabled();
        let tick = profile.then(std::time::Instant::now);
        let weight = self.session.resident(self.output);
        let normed = self.normalize_output(hidden)?;
        let mut logits = vec![0f32; self.output_rows];
        crate::gpu::gemv_or_cpu(
            self.output_ty,
            weight,
            self.output_rows,
            self.output_cols,
            &normed,
            &mut logits,
        )?;
        if let Some(tick) = tick {
            eprintln!(
                "LLMK_PROFILE lm_ms={:.1}",
                tick.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(logits)
    }
}
