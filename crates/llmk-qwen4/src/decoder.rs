//! Greedy decode: embed → (nhóm lớp)×N → LM head (mốc 7).

use std::path::Path;

use llmk_core::{ExpertMode, GgmlType, Session, SessionError};
use llmk_cpu::{GemvDType, GemvError, WorkerPool};

use crate::block_group::MoeSessionBind;
use crate::block_group::{
    BlockGroupError, BlockGroupState, block_group_step, merged_hidden_from_branches,
};
use crate::block_group_load::{BlockGroupHeap, block_group_enabled, block_group_moe_enabled};
use crate::embedding::{EmbedError, gather_bound};
use crate::exp::{ExpModel, ExpSequence, runtime_state_bytes};
use crate::model::{ModelError, QwenStackConfig, stack_config_from_index};
use crate::moe::ggml_gemv_dtype;
use crate::norm::{NormError, rms_norm};
use crate::stack_map::{
    global_ngram_block, moe_geom_from_index, moe_router_dtype, ngram_tensor_for_block,
};

#[derive(Debug)]
pub enum DecoderError {
    Session(SessionError),
    Model(ModelError),
    Embed(EmbedError),
    BlockGroup(BlockGroupError),
    Norm(NormError),
    Gemv(GemvError),
    Layout(String),
}

impl std::fmt::Display for DecoderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Session(err) => write!(f, "decode: {err}"),
            Self::Model(err) => write!(f, "decode: {err}"),
            Self::Embed(err) => write!(f, "{err}"),
            Self::BlockGroup(err) => write!(f, "{err}"),
            Self::Norm(err) => write!(f, "decode: {err}"),
            Self::Gemv(err) => write!(f, "decode: {err}"),
            Self::Layout(msg) => write!(f, "decode: {msg}"),
        }
    }
}

impl std::error::Error for DecoderError {}

impl From<SessionError> for DecoderError {
    fn from(err: SessionError) -> Self {
        Self::Session(err)
    }
}

impl From<ModelError> for DecoderError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl From<EmbedError> for DecoderError {
    fn from(err: EmbedError) -> Self {
        Self::Embed(err)
    }
}

impl From<BlockGroupError> for DecoderError {
    fn from(err: BlockGroupError) -> Self {
        Self::BlockGroup(err)
    }
}

impl From<NormError> for DecoderError {
    fn from(err: NormError) -> Self {
        Self::Norm(err)
    }
}

impl From<GemvError> for DecoderError {
    fn from(err: GemvError) -> Self {
        Self::Gemv(err)
    }
}

/// Runner một nhóm lớp; tham số nằm trong `BlockGroupHeap`.
pub struct BlockGroupRunner {
    heaps: Vec<BlockGroupHeap>,
    pub state: BlockGroupState,
    pub num_groups: u32,
    pub ngram_name: Option<String>,
    moe_bind: Option<MoeSessionBind>,
    moe_ty: Option<llmk_cpu::GemvDType>,
    moe_logits: Vec<f32>,
    moe_scratch: Vec<f32>,
}

impl BlockGroupRunner {
    pub fn from_heaps(
        heaps: Vec<BlockGroupHeap>,
        num_groups: u32,
        ngram_name: Option<String>,
        moe_geom: Option<crate::moe::MoeGeom>,
        moe_ty: Option<llmk_cpu::GemvDType>,
    ) -> Self {
        let hidden = heaps.first().map(|h| h.hidden).unwrap_or(1);
        let qsa_capacity = heaps.first().map(|h| h.qsa_capacity).unwrap_or(8);
        let logit_len = moe_geom.map(|g| g.num_experts).unwrap_or(1);
        Self {
            state: BlockGroupState::new(hidden, qsa_capacity),
            heaps,
            num_groups,
            ngram_name,
            moe_bind: moe_geom.map(|geom| MoeSessionBind {
                geom,
                ty: moe_ty.unwrap_or(llmk_cpu::GemvDType::F32),
                group_index: 0,
            }),
            moe_ty,
            moe_logits: vec![0f32; logit_len],
            moe_scratch: vec![0f32; hidden],
        }
    }

    fn heap_at(&self, group: u32) -> &BlockGroupHeap {
        self.heaps
            .get(group as usize)
            .or_else(|| self.heaps.first())
            .expect("runner phải có ít nhất một heap")
    }
}

pub(crate) struct Prepared {
    embed: Vec<f32>,
    ple: Option<Vec<f32>>,
}

pub struct GreedyDecoder {
    // Rust drops fields in declaration order. Release CUDA before its host keys.
    runtime: DecoderRuntime,
    model: DecoderModel,
    sequence: Sequence,
}

struct DecoderRuntime {
    gpu: Option<crate::gpu::Owner>,
    pool: WorkerPool,
}

struct Sequence {
    tokens_seen: u32,
    exp: Option<ExpSequence>,
}

struct DecoderModel {
    embed: llmk_core::GatherPlan,
    output: llmk_core::ResidentId,
    session: Session,
    cfg: QwenStackConfig,
    output_ty: GemvDType,
    output_rows: usize,
    output_cols: usize,
    norm_weight: Option<Vec<f32>>,
    group: Option<BlockGroupRunner>,
    exp: Option<ExpModel>,
}

impl DecoderModel {
    fn sequence(&self) -> Sequence {
        Sequence {
            tokens_seen: 0,
            exp: self.exp.as_ref().map(ExpModel::sequence),
        }
    }
}

impl GreedyDecoder {
    pub fn open(path: &Path, ram_bytes: u64, state_bytes: u64) -> Result<Self, DecoderError> {
        Self::open_mode(path, ram_bytes, state_bytes, false)
    }

    pub fn open_mode(
        path: &Path,
        ram_bytes: u64,
        state_bytes: u64,
        use_gpu: bool,
    ) -> Result<Self, DecoderError> {
        let mut gpu = use_gpu
            .then(crate::gpu::Owner::reserve)
            .transpose()
            .map_err(DecoderError::Layout)?;
        let peek = llmk_core::open(path).map_err(|err| DecoderError::Layout(err.to_string()))?;
        let state_bytes = state_bytes.max(runtime_state_bytes(&peek, 4096));
        let session = Session::open(path, ram_bytes, state_bytes)?;
        let cfg = stack_config_from_index(session.index())?;
        let output = session
            .index()
            .tensors
            .iter()
            .find(|t| t.name == cfg.output_tensor)
            .ok_or_else(|| DecoderError::Layout("output.weight mất khỏi index".into()))?;
        let output_ty = ggml_gemv_dtype(output.ty).ok_or_else(|| {
            DecoderError::Layout(format!("LM head dtype {:?} chưa GEMV", output.ty))
        })?;
        let (output_rows, output_cols) = lm_head_dims(&cfg, output.dims.as_slice())?;
        validate_output_bytes(output.ty, output.nbytes, output_rows, output_cols)?;

        let norm_weight = session
            .index()
            .tensors
            .iter()
            .find(|t| t.name.contains("norm") && t.class == llmk_core::TensorClass::Resident)
            .map(|t| read_f32_tensor(&session, &t.name))
            .transpose()?
            .filter(|w| w.len() == cfg.hidden);

        let exp = if session.index().meta_str("general.architecture") == Some("qwen4exp") {
            let model = ExpModel::load(&session, use_gpu)
                .map_err(|err| DecoderError::Layout(err.to_string()))?;
            if model.vocab() != cfg.vocab {
                return Err(DecoderError::Layout(format!(
                    "vocab embedding {} lệch stack {}",
                    model.vocab(),
                    cfg.vocab
                )));
            }
            Some(model)
        } else {
            None
        };
        let norm_weight = if exp.is_some() { None } else { norm_weight };

        let mut dec = DecoderModel {
            embed: session.gather_plan(&cfg.embed_tensor)?,
            output: session.resident_id(&cfg.output_tensor)?,
            session,
            cfg,
            output_ty,
            output_rows,
            output_cols,
            norm_weight,
            group: None,
            exp,
        };
        if dec.exp.is_none() && block_group_enabled(dec.session.index()) {
            let heap0 = BlockGroupHeap::load(&dec.session, 0)?;
            let loops = if dec.cfg.num_groups > 0 {
                dec.cfg.num_groups
            } else {
                1
            };
            let mut heaps = Vec::with_capacity(loops as usize);
            for g in 0..loops {
                heaps.push(BlockGroupHeap::load_or_fallback(&dec.session, g, &heap0)?);
            }
            let ngram = dec.cfg.ngram_tensor.clone().or_else(|| {
                let blk = global_ngram_block(dec.session.index());
                let name = ngram_tensor_for_block(blk);
                if dec.session.index().tensors.iter().any(|t| t.name == name) {
                    Some(name)
                } else {
                    None
                }
            });
            let moe_geom = if block_group_moe_enabled(dec.session.index()) {
                moe_geom_from_index(dec.session.index(), dec.cfg.hidden)
            } else {
                None
            };
            let moe_ty = moe_router_dtype(dec.session.index());
            dec.group = Some(BlockGroupRunner::from_heaps(
                heaps, loops, ngram, moe_geom, moe_ty,
            ));
        }
        if dec.session.plan().file.decision.mode == ExpertMode::Preload {
            let tick = std::time::Instant::now();
            let n = dec.session.preload_routed_experts()?;
            if n > 0 {
                let gib = dec.session.catalog().map_or(0.0, |cat| {
                    n as f64 * cat.per_expert_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                });
                eprintln!(
                    "llmk: nạp {n} expert vào RAM ({gib:.2} GiB) trong {:.1}s",
                    tick.elapsed().as_secs_f64()
                );
                let _ = std::io::Write::flush(&mut std::io::stderr());
            }
        }
        if let Some(owner) = &mut gpu {
            owner.attach(&dec.session).map_err(DecoderError::Layout)?;
            owner.install(|| crate::gpu::mem_report("open"));
        }
        Ok(Self {
            runtime: DecoderRuntime {
                gpu,
                pool: WorkerPool::new(decode_threads()),
            },
            sequence: dec.sequence(),
            model: dec,
        })
    }

    /// Bắt đầu chuỗi trống, giữ model, worker và cache trọng số RAM/VRAM.
    /// Nếu đồng bộ GPU thất bại, bỏ decoder thay vì tiếp tục từ trạng thái dở dang.
    pub fn reset(&mut self) -> Result<(), DecoderError> {
        if let Some(gpu) = &mut self.runtime.gpu {
            gpu.reset().map_err(DecoderError::Layout)?;
            gpu.install(|| crate::gpu::mem_report("reset"));
        }
        if let Some(group) = &mut self.model.group {
            let qsa = &group.state.qsa;
            group.state = BlockGroupState::new(qsa.hidden, qsa.capacity);
            group.moe_logits.fill(0.);
            group.moe_scratch.fill(0.);
        }
        self.sequence = self.model.sequence();
        Ok(())
    }

    fn run<T>(&mut self, f: impl FnOnce(&mut DecoderModel, &mut Sequence) -> T) -> T {
        let call = || f(&mut self.model, &mut self.sequence);
        self.runtime.pool.install(|| match &mut self.runtime.gpu {
            Some(gpu) => gpu.install(call),
            None => call(),
        })
    }

    /// D3: bộ nhớ GPU của decoder này. `None` khi chạy CPU. Đọc xong thì đỉnh tính lại.
    pub fn gpu_memory(&mut self) -> Option<crate::gpu::GpuMemory> {
        self.runtime.gpu.as_mut()?.install(crate::gpu::mem_stats)
    }

    /// D3: in dòng `LLMK_GPU_MEM` cho mốc `phase` khi bật `LLMK_GPU_MEM=1`.
    pub fn gpu_memory_report(&mut self, phase: &str) {
        if let Some(gpu) = &mut self.runtime.gpu {
            gpu.install(|| crate::gpu::mem_report(phase));
        }
    }

    pub fn attach_block_group(&mut self, runner: BlockGroupRunner) {
        self.model.group = Some(runner);
    }

    pub fn config(&self) -> &QwenStackConfig {
        &self.model.cfg
    }

    pub fn tokens_seen(&self) -> u32 {
        self.sequence.tokens_seen
    }

    pub fn has_block_group(&self) -> bool {
        self.model.group.is_some()
    }

    pub fn session(&self) -> &Session {
        &self.model.session
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.model.session
    }

    /// Prompt (`generate == false`) hoặc greedy một token (`generate == true`).
    pub fn step_token(
        &mut self,
        token_id: u32,
        generate: bool,
    ) -> Result<Option<u32>, DecoderError> {
        self.run(|model, seq| {
            let hidden = model.forward_prepared(seq, token_id, None)?;
            generate.then(|| model.select(&hidden)).transpose()
        })
    }

    /// Nạp `token_id` rồi trả logits cho token kế tiếp. Dùng cho so sánh teacher-forced.
    pub fn next_logits(&mut self, token_id: u32) -> Result<Vec<f32>, DecoderError> {
        self.run(|model, seq| {
            let hidden = model.forward_prepared(seq, token_id, None)?;
            model.lm_head(&hidden)
        })
    }

    /// Prefill cả lô `token_ids` theo lớp (`ExpModel::prefill_chunk`). `false` khi model hoặc
    /// đường card không hỗ trợ: chưa nạp token nào, caller chạy từng token.
    pub fn prefill_batch(&mut self, token_ids: &[u32]) -> Result<bool, DecoderError> {
        if token_ids.len() < 2 || self.model.exp.is_none() {
            return Ok(false);
        }
        if let Some(&bad) = token_ids
            .iter()
            .find(|&&t| t as usize >= self.model.cfg.vocab)
        {
            return Err(DecoderError::Layout(format!(
                "token {bad} vượt vocab {}",
                self.model.cfg.vocab
            )));
        }
        self.run(|model, seq| {
            let mut embeds = Vec::with_capacity(token_ids.len());
            for &token_id in token_ids {
                let mut embed = vec![0f32; model.cfg.hidden];
                gather_bound(
                    &mut model.session,
                    model.embed,
                    token_id,
                    model.cfg.hidden,
                    &mut embed,
                )?;
                embeds.push(embed);
            }
            let exp = model.exp.as_ref().expect("qwen4exp");
            let done = exp
                .prefill_chunk(
                    seq.exp.as_mut().expect("qwen4exp"),
                    &mut model.session,
                    &embeds,
                    token_ids,
                )
                .map_err(|err| DecoderError::Layout(err.to_string()))?;
            if done {
                seq.tokens_seen += token_ids.len() as u32;
            }
            Ok(done)
        })
    }

    /// D5: chạy `token` cùng các token đoán `draft` trong một lượt theo lô rồi kiểm từng vị trí
    /// bằng LM head. Trả các token greedy mới, ít nhất một: `draft[i]` được nhận khi trùng token
    /// greedy thứ `i`. Gặp token đoán sai thì khôi phục chuỗi về trước lượt và nạp lại phần đúng
    /// bằng đường từng token, nên sau lệnh chuỗi đã nạp đúng `token` và mọi token trả về trừ
    /// token cuối. Không kiểm được (CPU, model khác, thiếu VRAM) thì chạy một bước thường.
    pub fn generate_verified(
        &mut self,
        token: u32,
        draft: &[u32],
    ) -> Result<Vec<u32>, DecoderError> {
        if draft.is_empty() || self.model.exp.is_none() || self.runtime.gpu.is_none() {
            return Ok(vec![self.generate_next(token)?]);
        }
        let chunk: Vec<u32> = std::iter::once(token)
            .chain(draft.iter().copied())
            .collect();
        if let Some(&bad) = chunk.iter().find(|&&t| t as usize >= self.model.cfg.vocab) {
            return Err(DecoderError::Layout(format!(
                "token {bad} vượt vocab {}",
                self.model.cfg.vocab
            )));
        }
        let tick = llmk_env::PROFILE.on().then(std::time::Instant::now);
        let checked = self.run(
            |model, seq| -> Result<Option<(Vec<u32>, bool)>, DecoderError> {
                let mut embeds = Vec::with_capacity(chunk.len());
                for &id in &chunk {
                    let mut embed = vec![0f32; model.cfg.hidden];
                    gather_bound(
                        &mut model.session,
                        model.embed,
                        id,
                        model.cfg.hidden,
                        &mut embed,
                    )?;
                    embeds.push(embed);
                }
                let layout = |err: crate::exp::ExpError| DecoderError::Layout(err.to_string());
                let exp = model.exp.as_ref().expect("qwen4exp");
                let state = seq.exp.as_mut().expect("qwen4exp");
                let Some((mark, heads)) = exp
                    .verify_chunk(state, &mut model.session, &embeds, &chunk)
                    .map_err(layout)?
                else {
                    return Ok(None);
                };
                // `heads[i]` chỉ có nghĩa khi mọi token đoán trước nó đều đúng.
                let mut out = Vec::with_capacity(chunk.len());
                let lm = tick.map(|tick| tick.elapsed());
                for (i, id) in model.select_many(&heads)?.into_iter().enumerate() {
                    out.push(id);
                    if draft.get(i).is_some_and(|&guess| guess != id) {
                        break;
                    }
                }
                if let (Some(tick), Some(lm)) = (tick, lm) {
                    let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
                    eprintln!(
                        "LLMK_PROFILE verify_pass={} accepted={} chunk_ms={:.1} lm_ms={:.1}",
                        chunk.len(),
                        out.len(),
                        ms(lm),
                        ms(tick.elapsed() - lm)
                    );
                }
                if out.len() == chunk.len() {
                    seq.tokens_seen += chunk.len() as u32;
                    return Ok(Some((out, true)));
                }
                exp.rewind(state, mark).map_err(layout)?;
                Ok(Some((out, false)))
            },
        )?;
        match checked {
            None => Ok(vec![self.generate_next(token)?]),
            Some((out, true)) => Ok(out),
            Some((out, false)) => {
                // Phần đúng đã kiểm xong: nạp lại một lượt theo lô, không cần LM head.
                let keep = &chunk[..out.len()];
                let replayed = self.run(|model, seq| -> Result<bool, DecoderError> {
                    let mut embeds = Vec::with_capacity(keep.len());
                    for &id in keep {
                        let mut embed = vec![0f32; model.cfg.hidden];
                        gather_bound(
                            &mut model.session,
                            model.embed,
                            id,
                            model.cfg.hidden,
                            &mut embed,
                        )?;
                        embeds.push(embed);
                    }
                    let exp = model.exp.as_ref().expect("qwen4exp");
                    let state = seq.exp.as_mut().expect("qwen4exp");
                    let ran = exp
                        .replay_chunk(state, &mut model.session, &embeds, keep)
                        .map_err(|err| DecoderError::Layout(err.to_string()))?;
                    if ran {
                        seq.tokens_seen += keep.len() as u32;
                    }
                    Ok(ran)
                })?;
                if !replayed {
                    for &id in keep {
                        self.step_token(id, false)?;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Bước 1: làm nóng cache expert trên card sau lô prefill cuối (`ExpModel::prefill_warm`).
    pub fn prefill_warm(&mut self) -> Result<(), DecoderError> {
        self.run(|model, seq| {
            if let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) {
                exp.prefill_warm(state, &mut model.session)
                    .map_err(|err| DecoderError::Layout(err.to_string()))?;
            }
            Ok(())
        })
    }

    pub fn prefill(&mut self, token_id: u32) -> Result<(), DecoderError> {
        self.step_token(token_id, false).map(|_| ())
    }

    pub fn generate_next(&mut self, token_id: u32) -> Result<u32, DecoderError> {
        Ok(self.step_token(token_id, true)?.expect("generate"))
    }

    #[cfg(windows)]
    pub(crate) fn generate_g4(
        &mut self,
        token: u32,
        prepared: &mut Option<Prepared>,
        draft: Option<u32>,
    ) -> Result<u32, DecoderError> {
        self.run(|model, seq| {
            let hidden = model.forward_prepared(seq, token, prepared.take())?;
            let x = model.normalize_output(&hidden)?;
            let cfg = &model.cfg;
            let mut candidate = None;
            let best = crate::gpu::try_greedy(
                &mut model.session,
                model.output,
                model.output_rows,
                &x,
                |session| {
                    let (Some(id), Some(exp)) = (draft, model.exp.as_ref()) else {
                        return;
                    };
                    let mut embed = vec![0.; cfg.hidden];
                    if gather_bound(session, model.embed, id, cfg.hidden, &mut embed).is_ok()
                        && let Ok(ple) =
                            exp.gather_ple(seq.exp.as_ref().expect("qwen4exp"), session, id)
                    {
                        candidate = Some(Prepared { embed, ple });
                    }
                },
            )?;
            let Some(best) = best else {
                return model.select(&hidden);
            };
            if Some(best) == draft {
                *prepared = candidate;
            }
            Ok(best)
        })
    }
}

impl DecoderModel {
    fn select(&self, hidden: &[f32]) -> Result<u32, DecoderError> {
        let logits = self.lm_head(hidden)?;
        dump_logits(&logits)?;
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
    fn select_many(&self, hiddens: &[Vec<f32>]) -> Result<Vec<u32>, DecoderError> {
        let each = |this: &Self| hiddens.iter().map(|h| this.select(h)).collect();
        if hiddens.len() < 2 || llmk_env::LOGITS_DUMP.is_set() {
            return each(self);
        }
        let mut xs = Vec::with_capacity(hiddens.len() * self.output_cols);
        for hidden in hiddens {
            xs.extend_from_slice(&self.normalize_output(hidden)?);
        }
        #[cfg(windows)]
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

    fn forward_prepared(
        &mut self,
        seq: &mut Sequence,
        token_id: u32,
        prepared: Option<Prepared>,
    ) -> Result<Vec<f32>, DecoderError> {
        if token_id as usize >= self.cfg.vocab {
            return Err(DecoderError::Layout(format!(
                "token {token_id} vượt vocab {}",
                self.cfg.vocab
            )));
        }
        let profile = profile_enabled();
        let tick = profile.then(std::time::Instant::now);
        let Prepared { embed, ple } = if let Some(input) = prepared {
            input
        } else {
            let mut embed = vec![0f32; self.cfg.hidden];
            gather_bound(
                &mut self.session,
                self.embed,
                token_id,
                self.cfg.hidden,
                &mut embed,
            )?;
            Prepared { embed, ple: None }
        };
        if let Some(tick) = tick {
            eprintln!(
                "LLMK_PROFILE embed_ms={:.1}",
                tick.elapsed().as_secs_f64() * 1000.0
            );
        }

        let hidden = if let Some(exp) = &self.exp {
            exp.step_prepared(
                seq.exp.as_mut().expect("qwen4exp"),
                &mut self.session,
                &embed,
                token_id,
                ple,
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

    fn normalize_output(&self, hidden: &[f32]) -> Result<Vec<f32>, DecoderError> {
        let mut normed = hidden.to_vec();
        if let Some(w) = &self.norm_weight {
            let mut tmp = vec![0f32; hidden.len()];
            rms_norm(hidden, w, 1e-6, &mut tmp)?;
            normed = tmp;
        }
        Ok(normed)
    }

    fn lm_head(&self, hidden: &[f32]) -> Result<Vec<f32>, DecoderError> {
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

/// Số luồng decode: `LLMK_THREADS` nếu đặt, không thì 3/4 số luồng logic.
/// Worker quay chờ giữa các GEMV; để trống vài luồng logic thì luồng gọi không phải chia
/// nhân với một worker đang quay. Trên i5-13400F (16 luồng), 12 nhanh hơn 16 khoảng 15%.
fn decode_threads() -> usize {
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

fn profile_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PROFILE.on())
}

fn run_group_stack(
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

fn lm_head_dims(cfg: &QwenStackConfig, dims: &[u64]) -> Result<(usize, usize), DecoderError> {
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
        "output.weight không khớp [vocab, hidden]".into(),
    ))
}

fn validate_output_bytes(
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

fn lm_weight_bytes(ty: GgmlType, rows: usize, cols: usize) -> Result<usize, DecoderError> {
    match ty {
        GgmlType::F32 => Ok(rows * cols * 4),
        GgmlType::BF16 => Ok(rows * cols * 2),
        GgmlType::Q8_0 => Ok(rows * (cols / 32 * 34).max(34)),
        GgmlType::Q5_0 if cols.is_multiple_of(32) => Ok(rows * (cols / 32 * 22)),
        GgmlType::Q4K if cols.is_multiple_of(256) => Ok(rows * (cols / 256 * 144)),
        // `output.weight` của file Q4_K_M thường là Q6_K.
        GgmlType::Q6K if cols.is_multiple_of(256) => Ok(rows * (cols / 256 * 210)),
        _ => Err(DecoderError::Layout(format!("{ty:?} chưa hỗ trợ LM head"))),
    }
}

fn read_f32_tensor(session: &Session, name: &str) -> Result<Vec<f32>, DecoderError> {
    let bytes = session.resident_tensor(name)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(DecoderError::Layout(format!("{name} không phải F32")));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// Bước 6: `LLMK_LOGITS_DUMP=<file>` ghi logits f32 (little-endian) của mỗi bước sinh nối tiếp
/// vào file, để so prefill tối ưu với prefill chính xác theo sai số (`ref/prefill_check.ps1`).
fn dump_logits(logits: &[f32]) -> Result<(), DecoderError> {
    let Some(path) = llmk_env::LOGITS_DUMP.os() else {
        return Ok(());
    };
    append_logits(Path::new(&path), logits)
}

fn append_logits(path: &Path, logits: &[f32]) -> Result<(), DecoderError> {
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| std::io::Write::write_all(&mut file, &bytes))
        .map_err(|err| DecoderError::Layout(format!("LLMK_LOGITS_DUMP {}: {err}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_picks_largest_logit() {
        assert_eq!(argmax_greedy(&[0.1, 0.9, 0.2]), 1);
    }

    #[test]
    fn dump_reports_unwritable_destination() {
        let err = append_logits(&std::env::temp_dir(), &[1.0]).unwrap_err();
        assert!(err.to_string().contains("LLMK_LOGITS_DUMP"));
    }
}
