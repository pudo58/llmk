//! Greedy decode: embed → (nhóm lớp)×N → LM head (mốc 7).

use std::path::Path;

use llmk_core::{ExpertLoad, GgmlType, Session, SessionError};
use llmk_cpu::{GemvDType, GemvError, WorkerPool};

use llmk_consts::decoder::gpu::rt::{PIN_AUTO_MIN_FREE, PIN_SHARED_MIN_FREE};

use crate::block_group::MoeSessionBind;
use crate::block_group::{
    BlockGroupError, BlockGroupState, block_group_step, merged_hidden_from_branches,
};
use crate::block_group_load::{BlockGroupHeap, block_group_enabled, block_group_moe_enabled};
use crate::embedding::{EmbedError, gather_bound, gather_bound_many};
use crate::exp::{ExpModel, ExpSequence, runtime_state_bytes};
use crate::model::{ModelError, QwenStackConfig, stack_config_from_index};
use crate::moe::ggml_gemv_dtype;
use crate::norm::{NormError, rms_norm};
use crate::stack_map::{
    global_ngram_block, moe_geom_from_index, moe_router_dtype, ngram_tensor_for_block,
};

mod books;
pub(crate) use books::Books;
mod generate;
mod head;
mod known;
mod late;
mod mold;
mod resume;
mod sample;
pub(crate) mod share;
mod shelf;
pub(crate) use generate::Draw;
pub use head::*;
pub(crate) use known::ReadKnown;
use late::LateRetry;
pub use mold::Mold;
pub(crate) use mold::{WriteSure, again};
pub(crate) use resume::Resume;
pub(crate) use sample::Dice;
pub use sample::Sampling;
pub(crate) use share::MakeWay;
use shelf::Shelf;
pub(crate) use shelf::Swap;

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

pub struct GreedyDecoder {
    // Rust drops fields in declaration order. Release CUDA before its host keys.
    pub(crate) runtime: DecoderRuntime,
    pub(crate) model: DecoderModel,
    sequence: Sequence,
    pub(crate) shelf: Shelf,
}

pub(crate) struct DecoderRuntime {
    gpu: Option<crate::gpu::Owner>,
    pool: WorkerPool,
    /// Lượt nạp expert vào RAM. Xong rồi vẫn giữ khi đang nhường máy, để trả RAM và nạp lại được.
    load: Option<ExpertLoad>,
    /// Mọi expert đã vào RAM và phần cần ghim đã ghim.
    settled: bool,
    share: Option<share::Share>,
}

impl DecoderRuntime {
    /// Đoán token có lợi khi card không giữ hết expert: bước thường phải đợi host từng lớp. Card
    /// giữ hết thì bước thường chạy liền, chưa đo thấy lượt kiểm nhanh hơn.
    pub(crate) fn prefers_drafts(&mut self, model: &DecoderModel) -> bool {
        match (&mut self.gpu, &model.exp) {
            (Some(gpu), Some(exp)) => !gpu.install(|| exp.on_card()),
            _ => false,
        }
    }

    /// Expert còn đang nạp vào RAM.
    pub(crate) fn loading(&self) -> bool {
        self.load.as_ref().is_some_and(|load| load.left() > 0)
    }

    /// Đợi mọi expert vào RAM rồi ghim chúng. Không bắt buộc: lượt chạy tự đợi expert nó cần. Dùng
    /// khi phép đo không được lẫn thời gian nạp.
    pub(crate) fn finish_load(&mut self, model: &DecoderModel) -> Result<(), DecoderError> {
        let Some(load) = self.load.as_ref().filter(|_| !self.settled) else {
            return Ok(());
        };
        // Đang nhường RAM: phần đã trả phải ở ngoài, không ghim.
        if load.giving() {
            return Ok(());
        }
        let least = match self.share {
            Some(_) => PIN_SHARED_MIN_FREE,
            None => PIN_AUTO_MIN_FREE,
        };
        let session = &model.session;
        for count in 1..=load.layers() {
            load.wait_layers(count)?;
            // Lần ghim cuối nằm dưới, sau khi mọi lớp đã vào.
            if let Some(owner) = self.gpu.as_mut().filter(|_| load.left() > 0) {
                owner
                    .pin_ram(session, load.left(), least)
                    .map_err(DecoderError::Layout)?;
            }
        }
        let (bytes, secs) = load.progress();
        llmk_env::say!(
            "llmk: nạp {:.2} GiB expert vào RAM trong {secs:.1}s",
            "llmk: loaded {:.2} GiB of experts into RAM in {secs:.1}s",
            bytes as f64 / (1u64 << 30) as f64
        );
        let _ = std::io::Write::flush(&mut std::io::stderr());
        if let Some(owner) = &mut self.gpu {
            owner
                .pin_ram(session, 0, least)
                .map_err(DecoderError::Layout)?;
        }
        self.settled = true;
        if self.share.is_none() {
            self.load = None;
        }
        Ok(())
    }

    pub(crate) fn card_name(&mut self) -> Option<String> {
        self.gpu.as_mut()?.install(crate::gpu::card_name)
    }

    /// Runtime GPU đã hỏng sau lỗi đồng bộ: mọi lượt sau đều lỗi, kể cả `reset`.
    pub(crate) fn needs_reopen(&mut self) -> bool {
        self.gpu
            .as_mut()
            .is_some_and(|gpu| gpu.install(|| crate::gpu::healthy().is_err()))
    }
}

struct Sequence {
    tokens_seen: u32,
    exp: Option<ExpSequence>,
    /// Các mốc quay về được, vị trí tăng dần (`Resume::mark_turn`). Đặt lại chuỗi là bỏ hết mốc.
    turns: Vec<crate::exp::TurnMark>,
    /// Lô prefill vừa rồi bị dừng trước `prefill_warm`: card chưa có expert cho decode.
    cold: bool,
}

pub(crate) struct DecoderModel {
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
    /// Nhóm chữ viết của từng token, cho `Sampling::lock`. Rỗng là không khoá được.
    pub(crate) scripts: Vec<u8>,
}

impl DecoderModel {
    /// Số lớp và số expert mỗi lớp.
    pub(crate) fn moe_shape(&self) -> Option<(usize, usize)> {
        self.exp.as_ref().map(crate::exp::moe_shape)
    }

    fn sequence(&self) -> Sequence {
        Sequence {
            tokens_seen: 0,
            exp: self.exp.as_ref().map(ExpModel::sequence),
            turns: Vec::new(),
            cold: false,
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
        let gpu = use_gpu
            .then(crate::gpu::Owner::reserve)
            .transpose()
            .map_err(DecoderError::Layout)?;
        let index = llmk_core::open(path).map_err(|err| DecoderError::Layout(err.to_string()))?;
        let state_bytes = state_bytes.max(runtime_state_bytes(&index, 0, use_gpu));
        // Chạy trên card thì card giữ bản chính của trọng số resident.
        let session = Session::open_index(path, index, ram_bytes, state_bytes, use_gpu)?;
        let cfg = stack_config_from_index(session.index())?;
        let (output, output_ty) = output_tensor(session.index(), &cfg)?;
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

        // Theo đúng tên ghi trong file, không theo tiền tố dò được.
        let arch = session.index().spec().name.as_deref();
        let exp = if arch
            .and_then(llmk_core::Arch::from_name)
            .is_some_and(llmk_core::Arch::runs_exp)
        {
            let model = ExpModel::load(&session, use_gpu)
                .map_err(|err| DecoderError::Layout(err.to_string()))?;
            if model.vocab() != cfg.vocab {
                return Err(DecoderError::Layout(llmk_env::text!(
                    "vocab embedding {} lệch stack {}",
                    "embedding vocab {} differs from stack {}",
                    model.vocab(),
                    cfg.vocab
                )));
            }
            Some(model)
        } else if let Some(arch) = arch {
            // File thật của kiến trúc khác: báo lỗi thay vì chạy stack thu nhỏ ra token sai.
            return Err(DecoderError::Layout(llmk_env::text!(
                "architecture {arch} chưa hỗ trợ (cần qwen4exp, qwen35moe, qwen3moe, gpt-oss, qwen3 hoặc llama)",
                "architecture {arch} is not supported (needs qwen4exp, qwen35moe, qwen3moe, gpt-oss, qwen3 or llama)"
            )));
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
            scripts: Vec::new(),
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
        // Expert đọc trên luồng nền trong lúc card nhận trọng số resident, và cả sau khi mở xong:
        // lượt chạy nào cần expert chưa vào RAM thì đợi đúng expert đó.
        if use_gpu {
            dec.session.hot_pool().prefetch();
        }
        let load = ExpertLoad::begin(&mut dec.session)?;
        // Khai báo lại sau `dec`: nếu một bước dưới lỗi, runtime GPU phải huỷ trước `Session`,
        // vì card còn ghim trang nhớ của nó.
        let mut gpu = gpu;
        if let Some(owner) = &mut gpu {
            let watch = llmk_core::LoadWatch::start();
            owner.attach(&dec.session).map_err(DecoderError::Layout)?;
            drop(watch);
            if load.is_none() {
                owner
                    .pin_ram(&dec.session, 0, PIN_AUTO_MIN_FREE)
                    .map_err(DecoderError::Layout)?;
            }
            owner.install(|| crate::gpu::mem_report("open"));
            if let Some(exp) = &dec.exp {
                owner
                    .install(|| exp.fill_card(&mut dec.session))
                    .map_err(|err| DecoderError::Layout(err.to_string()))?;
            }
        }
        Ok(Self {
            runtime: DecoderRuntime {
                gpu,
                pool: WorkerPool::new(decode_threads()),
                load,
                settled: false,
                share: None,
            },
            sequence: dec.sequence(),
            model: dec,
            shelf: Shelf::default(),
        })
    }

    /// Bắt đầu chuỗi trống, giữ model, worker và cache trọng số RAM/VRAM.
    /// Nếu đồng bộ GPU thất bại, bỏ decoder thay vì tiếp tục từ trạng thái dở dang.
    pub fn reset(&mut self) -> Result<(), DecoderError> {
        self.reset_with_cache(true)
    }

    /// `LLMK_DETERMINISTIC` luôn bỏ cache expert: kết quả không phụ thuộc các chuỗi trước.
    pub(crate) fn reset_with_cache(&mut self, keep_experts: bool) -> Result<(), DecoderError> {
        let keep_experts = keep_experts && !llmk_env::DETERMINISTIC.on();
        if let Some(gpu) = &mut self.runtime.gpu {
            gpu.reset(keep_experts).map_err(DecoderError::Layout)?;
            gpu.install(|| crate::gpu::mem_report("reset"));
        }
        if !keep_experts {
            self.model.session.reset_expert_lru()?;
        }
        if let Some(group) = &mut self.model.group {
            let qsa = &group.state.qsa;
            group.state = BlockGroupState::new(qsa.hidden, qsa.capacity);
            group.moe_logits.fill(0.);
            group.moe_scratch.fill(0.);
        }
        self.sequence = self.model.sequence();
        crate::exp::habit::restore(&[]);
        Ok(())
    }

    /// Mỗi lượt suy luận đi qua đây. R8i: runtime GPU hỏng thì từ chối trước khi tính.
    fn run<T>(
        &mut self,
        f: impl FnOnce(&mut DecoderModel, &mut Sequence) -> Result<T, DecoderError>,
    ) -> Result<T, DecoderError> {
        let call = || {
            crate::gpu::healthy().map_err(DecoderError::Layout)?;
            f(&mut self.model, &mut self.sequence)
        };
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
    /// Cho test: so bảng expert trên card với bảng host của runtime. `None` khi
    /// chạy CPU; `Some(Ok(n))` khi khớp, `n` là số expert đang có trên card.
    #[doc(hidden)]
    pub fn gpu_expert_table_check(&mut self) -> Option<Result<usize, String>> {
        Some(self.runtime.gpu.as_mut()?.install(crate::gpu::etab_check))
    }

    /// R8a: in rồi bỏ các bộ đếm profile dồn trước prefill, để dòng `prefill_batch` chỉ gồm
    /// prefill. Nhãn `prefill_before` vì `serve` gọi lại sau lượt trước, không chỉ sau lúc mở.
    pub(crate) fn begin_prefill_profile(&mut self) {
        let session = &mut self.model.session;
        let note = match &mut self.runtime.gpu {
            Some(gpu) => gpu.install(|| crate::exp::profile_drain(session)),
            None => crate::exp::profile_drain(session),
        };
        eprintln!("LLMK_PROFILE prefill_before {note}");
    }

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
        self.step_with_dump(token_id, generate, None)
    }

    pub(crate) fn step_with_dump(
        &mut self,
        token_id: u32,
        generate: bool,
        dump: Option<&std::fs::File>,
    ) -> Result<Option<u32>, DecoderError> {
        self.run_token(|model, seq| {
            let hidden = model.forward_token(seq, token_id)?;
            generate.then(|| model.select(&hidden, dump)).transpose()
        })
    }

    /// Nạp `token_id` rồi trả logits cho token kế tiếp. Dùng cho so sánh teacher-forced.
    pub fn next_logits(&mut self, token_id: u32) -> Result<Vec<f32>, DecoderError> {
        self.run_token(|model, seq| {
            let hidden = model.forward_token(seq, token_id)?;
            model.lm_head(&hidden)
        })
    }
}

/// Tensor LM head của model và kiểu nhân của nó.
fn output_tensor<'a>(
    index: &'a llmk_core::GgufIndex,
    cfg: &QwenStackConfig,
) -> Result<(&'a llmk_core::TensorInfo, GemvDType), DecoderError> {
    let found = index.tensors.iter().find(|t| t.name == cfg.output_tensor);
    let output = found.ok_or_else(|| {
        let gone = llmk_env::tr!(
            "output.weight mất khỏi index",
            "output.weight is gone from the index"
        );
        DecoderError::Layout(gone.into())
    })?;
    let ty = ggml_gemv_dtype(output.ty).ok_or_else(|| {
        DecoderError::Layout(llmk_env::text!(
            "LM head dtype {:?} chưa GEMV",
            "LM head dtype {:?} has no GEMV yet",
            output.ty
        ))
    })?;
    Ok((output, ty))
}

/// Xem `ExpModel::joins_tail`.
pub(crate) fn joins_tail(dec: &GreedyDecoder) -> bool {
    dec.model.exp.as_ref().is_some_and(ExpModel::joins_tail)
}

/// Lô đọc tự giữ lại expert nóng cho lúc viết (gpt-oss trên card): không cần chừa đuôi đọc từng token.
pub(crate) fn keeps_hot(dec: &GreedyDecoder) -> bool {
    dec.model.exp.as_ref().is_some_and(ExpModel::keeps_hot)
}

/// Card giữ được mọi expert của model (`card_keeps`): lúc viết không hỏi tới cache RAM, nên không cần đuôi đọc
/// từng token. Cùng điều kiện với `card_first`, để vài expert bị đẩy khỏi card không đưa đuôi đó trở lại.
pub(crate) fn keeps_experts(dec: &mut GreedyDecoder) -> bool {
    match (&mut dec.runtime.gpu, dec.model.moe_shape()) {
        (Some(gpu), Some((layers, experts))) => {
            gpu.install(|| crate::exp::card_keeps(layers * experts))
        }
        _ => false,
    }
}

/// Model FFN thường, không có expert, đang chạy trên card.
pub(crate) fn plain_on_card(dec: &GreedyDecoder) -> bool {
    dec.runtime.gpu.is_some() && dec.model.exp.as_ref().is_some_and(ExpModel::plain_ffn)
}

/// (tiếp sức đang nghỉ, số lượt tiếp sức đã chạy).
#[cfg(test)]
pub(crate) fn relay_state(dec: &GreedyDecoder) -> Option<(bool, u64)> {
    dec.model.exp.as_ref().map(crate::exp::relay_state)
}

#[cfg(test)]
mod tests;
