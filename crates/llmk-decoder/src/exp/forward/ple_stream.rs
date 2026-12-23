//! Bước 7 theo đoạn trong `chunk_dev`: gom hàng PLE của lô thành vài đoạn. Đoạn đầu gom cùng
//! lúc với lớp 0; mỗi đoạn sau gom cùng lúc với PLE lớp 1 (GEMM key/value, conv) của đoạn trước.
//! Byte hàng và phép tính từng token như gom cả lô rồi `chunk_ple`.

use super::super::ple::{PleRun, PleWeights};
use super::super::weights::LayerWeights;
use super::*;

/// PLE lớp 1, residual liền nhau của lô trên card và ranh giới (cuối) từng đoạn token.
pub(super) struct PleStream<'w> {
    weights: &'w PleWeights,
    base: u64,
    ends: Vec<usize>,
}

impl<'w> PleStream<'w> {
    /// `None` thì đi đường cũ: PLE không chạy theo lô, lô ngắn hơn số đoạn, lớp 1 không có
    /// PLE, hoặc residual của lô không liền nhau.
    pub(super) fn plan(
        batch: bool,
        layers: &'w [LayerWeights],
        packed: Option<u64>,
        n: usize,
    ) -> Option<Self> {
        let parts = llmk_consts::decoder::exp::forward::PLE_PARTS;
        if !batch || n < parts {
            return None;
        }
        let weights = layers.get(1)?.ple.as_ref()?;
        let base = packed?;
        let ends = (1..=parts).map(|k| n * k / parts).collect();
        Some(Self {
            weights,
            base,
            ends,
        })
    }

    /// Token cuối (không gồm) của từng đoạn; đoạn đầu gom cùng lớp 0.
    pub(super) fn ends(&self) -> &[usize] {
        &self.ends
    }

    /// `ples` là vector PLE của đoạn đầu; gom tiếp các đoạn sau vào đó, mỗi lần gom thì tính
    /// PLE lớp 1 của đoạn vừa có. `true` khi residual cả lô đã cộng PLE lớp 1 và ghi lên card;
    /// `false` (GEMM không chạy được) thì chưa đổi gì, lớp 1 đi `chunk_ple` như cũ.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rest(
        self,
        session: &mut Session,
        cfg: &ExpConfig,
        table: llmk_core::GatherPlan,
        before: &[u32],
        tokens: &[u32],
        state: &mut ExpState,
        ples: &mut Vec<Vec<f32>>,
        ahead: Option<&llmk_core::RowAhead>,
    ) -> Result<bool, ExpError> {
        let mut run: Option<PleRun> = None;
        let mut ok = true;
        let part_max = (0..self.ends.len())
            .map(|k| self.ends[k] - if k == 0 { 0 } else { self.ends[k - 1] })
            .max()
            .unwrap_or(0);
        for k in 0..self.ends.len() {
            let a = if k == 0 { 0 } else { self.ends[k - 1] };
            let b = self.ends[k];
            let got = {
                let part = &ples[a..b];
                let mut step = |s: &mut Session| -> Result<(), ExpError> {
                    if !ok {
                        return Ok(());
                    }
                    if run.is_none() {
                        run = Some(PleRun::start(
                            s,
                            cfg,
                            state,
                            self.weights,
                            self.base,
                            (tokens.len(), part_max),
                        )?);
                    }
                    if let Some(r) = run.as_mut() {
                        ok = r.part(s, cfg, self.weights, part)?;
                    }
                    Ok(())
                };
                match self.ends.get(k + 1) {
                    Some(&c) => {
                        let mut ctx = before.to_vec();
                        ctx.extend_from_slice(&tokens[..b]);
                        Some(super::super::ple::gather_while(
                            session,
                            table,
                            cfg,
                            &ctx,
                            &tokens[b..c],
                            ahead.map(|a| (a, k + 1)),
                            Some(step),
                        )?)
                    }
                    None => {
                        step(session)?;
                        None
                    }
                }
            };
            if let Some(got) = got {
                ples.extend(got);
            }
        }
        match run {
            Some(r) if ok => {
                r.finish(cfg, state, self.weights, self.base)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}
