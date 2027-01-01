//! Token decode chạy liền: chọn đường cho từng khối và đọc kết quả một lần ở cuối token.

use super::*;
use crate::gpu::FlowMode;

/// Chế độ của token đang chạy và các lớp có MoE chạy liền.
pub(super) struct FlowToken {
    pub mode: FlowMode,
    moe: Vec<usize>,
}

/// Các bước của token chạy liền trên `ExpModel`.
pub(super) trait FlowLayers {
    /// `state` là trạng thái trước `rows` token sắp chạy.
    fn flow_begin(&self, state: &ExpState, rows: usize) -> Result<FlowToken, ExpError>;

    /// Khối của `layer` khi `x` nằm trên card: con trỏ đầu ra, và `true` khi gain của combine
    /// phải tính trên card (`inject` không được đọc về).
    fn block_dev(
        &self,
        flow: &FlowToken,
        session: &Session,
        state: &mut ExpState,
        layer: usize,
        x_dev: u64,
        inject: &mut [f32],
    ) -> Result<Option<(u64, bool)>, ExpError>;

    /// MoE chạy liền của `layer`, đã xếp cả combine. `false`: caller đi đường thường.
    fn ffn_flow(
        &self,
        flow: &mut FlowToken,
        session: &Session,
        layer: usize,
        x_dev: u64,
    ) -> Result<bool, ExpError>;

    /// Nối K/V mới của token vào host, trả hàng router của mọi lớp. Gọi sau lần đợi cuối token.
    fn flow_read(&self, state: &mut ExpState) -> Vec<[u32; 25]>;

    /// Sau lần đợi cuối token: nối K/V mới vào host, kiểm mọi expert đã trúng card.
    fn flow_finish(&self, flow: &FlowToken, state: &mut ExpState) -> Result<(), ExpError>;
}

impl FlowLayers for ExpModel {
    fn flow_begin(&self, state: &ExpState, rows: usize) -> Result<FlowToken, ExpError> {
        let cfg = &self.cfg;
        let mode = crate::gpu::flow_begin(
            cfg.n_layers * rows,
            cfg.n_layers * cfg.experts,
            super::super::attn::new_floats(cfg) * rows,
            (
                state.k_cache.len(),
                state.tokens.len() + rows,
                self.plan.kv_words(cfg),
            ),
        )?;
        Ok(FlowToken {
            mode,
            moe: Vec::new(),
        })
    }

    fn block_dev(
        &self,
        flow: &FlowToken,
        session: &Session,
        state: &mut ExpState,
        layer: usize,
        x_dev: u64,
        inject: &mut [f32],
    ) -> Result<Option<(u64, bool)>, ExpError> {
        let cfg = &self.cfg;
        let block = &self.weights.layers[layer].block;
        if flow.mode.block {
            let y = match block {
                BlockWeights::Delta(w) => {
                    match super::super::deltanet::chunk_job(session, cfg, state, layer, w, x_dev) {
                        Some(job) => crate::gpu::flow_delta(&job)?,
                        None => None,
                    }
                }
                BlockWeights::Attn(w) => {
                    use super::super::attn;
                    let kind =
                        attn::relay_kind(cfg, state, layer, w, 0).filter(|_| flow.mode.relay);
                    match kind {
                        Some(pick) => {
                            let y = attn::step_relay(session, cfg, state, layer, w, x_dev, pick)?;
                            let gone = || {
                                ExpError::Layout(llmk_env::text!(
                                    "attention lớp {layer} rời card",
                                    "attention layer {layer} left the card"
                                ))
                            };
                            Some(y.ok_or_else(gone)?)
                        }
                        None => attn::step_flow(session, cfg, state, layer, w, x_dev)?,
                    }
                }
            };
            if let Some(y) = y {
                return Ok(Some((y, true)));
            }
        }
        let y = match block {
            BlockWeights::Delta(w) => {
                super::super::deltanet::step_dev(session, cfg, state, layer, w, x_dev, inject)?
            }
            BlockWeights::Attn(w) => {
                super::super::attn::step_dev(session, cfg, state, layer, w, x_dev, inject)?
            }
        };
        Ok(y.map(|y| (y, false)))
    }

    fn ffn_flow(
        &self,
        flow: &mut FlowToken,
        session: &Session,
        layer: usize,
        x_dev: u64,
    ) -> Result<bool, ExpError> {
        let w = &self.weights.layers[layer].ffn;
        if flow.mode.block
            && let Some(y) = super::super::ffn::dense_step(session, &self.cfg, w, x_dev)?
        {
            crate::gpu::flow_combine(y, None, self.cfg.hidden)?;
            return Ok(true);
        }
        if !flow.mode.moe {
            return Ok(false);
        }
        let Some(y) = super::super::ffn::step_flow(session, &self.cfg, layer, w, x_dev)? else {
            return Ok(false);
        };
        crate::gpu::flow_combine(y, None, self.cfg.hidden)?;
        flow.moe.push(layer);
        Ok(true)
    }

    fn flow_read(&self, state: &mut ExpState) -> Vec<[u32; 25]> {
        let (routes, rows) = crate::gpu::flow_take();
        for (slot, row) in rows {
            super::super::attn::push_new(&self.cfg, state, slot, &row);
        }
        routes
    }

    fn flow_finish(&self, flow: &FlowToken, state: &mut ExpState) -> Result<(), ExpError> {
        let routes = self.flow_read(state);
        for &layer in &flow.moe {
            let rb = routes.get(layer).ok_or_else(|| {
                ExpError::Layout(
                    llmk_env::tr!(
                        "thiếu kết quả router của token",
                        "missing router result for the token"
                    )
                    .into(),
                )
            })?;
            super::super::ffn::settle_route(&self.cfg, layer, rb)?;
        }
        Ok(())
    }
}

impl FlowToken {
    /// Các lớp có MoE chạy liền trong token này.
    pub(super) fn moe_layers(&self) -> &[usize] {
        &self.moe
    }
}

impl ExpModel {
    /// Card đang giữ mọi expert của model (gọi trong `Owner::install`).
    pub(crate) fn on_card(&self) -> bool {
        crate::gpu::card_holds(self.cfg.n_layers * self.cfg.experts)
    }

    /// Lô prefill cuối nhận thêm phần lẻ của prompt. Model có DeltaNet giữ cỡ lô cũ: mốc quay lại của hội
    /// thoại nằm ở ranh giới lô.
    pub(crate) fn joins_tail(&self) -> bool {
        self.plan.layer_fallback()
    }

    pub(crate) fn keeps_hot(&self) -> bool {
        self.cfg.oss.is_some() && self.plan.layer_fallback()
    }

    pub(crate) fn plain_ffn(&self) -> bool {
        self.cfg.dense()
    }

    /// Xem `ffn::fill_card`.
    pub(crate) fn fill_card(&self, session: &mut Session) -> Result<usize, ExpError> {
        super::super::ffn::fill_card(session, &self.cfg, &self.weights.layers)
    }
}

/// Số lớp và số expert mỗi lớp.
pub(crate) fn moe_shape(model: &ExpModel) -> (usize, usize) {
    (model.cfg.n_layers, model.cfg.experts)
}

/// Chép `keys` (từ nguội tới nóng) lên card từ RAM. Trả số expert đã chép.
pub(crate) fn warm_experts(
    model: &ExpModel,
    session: &mut Session,
    keys: &[llmk_core::ExpertKey],
) -> Result<usize, ExpError> {
    let layers = model.weights.layers.iter();
    let ffns: Vec<_> = layers.map(|layer| &layer.ffn).collect();
    Ok(super::super::ffn::warm(session, &model.cfg, &ffns, keys)?.0)
}
