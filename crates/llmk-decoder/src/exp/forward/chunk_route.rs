//! Router của một lớp cho cả lô prefill: chọn expert và shared expert của từng token.

use super::super::ffn::{self, ChunkTok, CopyGuard};
use super::super::plan::Prefill;
use super::chunk_layer::LayerRun;
use super::chunk_run::{ChunkRun, gains_rows, since};
use super::*;

/// Đường router đã chạy.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RouteBy {
    /// Chiếu cả lô trên card, chọn trên CPU (router khác 256/8).
    Host,
    /// Router và shared expert của cả lô trên card, coi mọi expert là trượt.
    Lot,
    /// D5: router và expert trúng của cả lượt kiểm trong một lần xếp lệnh.
    Many,
    Token,
}

pub(super) struct Routes {
    pub(super) by: RouteBy,
    pub(super) toks: Vec<ChunkTok>,
    /// Mốc chép đặt trước shared expert, chỉ có ở `RouteBy::Lot`.
    pub(super) fence: Option<CopyGuard>,
}

impl Routes {
    fn new(by: RouteBy, toks: Vec<ChunkTok>) -> Self {
        Self {
            by,
            toks,
            fence: None,
        }
    }
}

impl LayerRun<'_> {
    /// HC trước FFN và router, đi đường đầu tiên mà card nhận. Cổng của mọi token đã ở
    /// `tok_gains`. `None`: router phải chạy trên host từng token (`ffn_tokens`).
    pub(super) fn route(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
    ) -> Result<Option<Routes>, ExpError> {
        if self.model.plan.layer_fallback() {
            if !self.layer_fits(cx, session) {
                return Ok(None);
            }
            if self.model.plan.prefill == Prefill::CardRows
                && let Some((toks, fence)) = self.route_lot(cx, seq, session)?
            {
                return Ok(Some(Routes {
                    fence: Some(fence),
                    ..Routes::new(RouteBy::Lot, toks)
                }));
            }
            let rows = self.route_host(cx, session)?;
            return Ok(rows.map(|toks| Routes::new(RouteBy::Host, toks)));
        }
        // D5: router theo lô báo mọi expert là trượt (đúng với prefill cache nguội). Lượt kiểm
        // chạy trên cache đã nóng: expert trúng tính trên card cùng shared như decode, chỉ
        // expert trượt về CPU.
        if !ffn::MissOnCpu::active()
            && let Some((toks, fence)) = self.route_lot(cx, seq, session)?
        {
            return Ok(Some(Routes {
                fence: Some(fence),
                ..Routes::new(RouteBy::Lot, toks)
            }));
        }
        if cx.verify
            && let Some(toks) = self.route_many(cx, session)?
        {
            return Ok(Some(Routes::new(RouteBy::Many, toks)));
        }
        let toks = self.route_tokens(cx, session)?;
        Ok(Some(Routes::new(RouteBy::Token, toks)))
    }

    /// Đường trượt theo lô giữ mọi expert riêng biệt của lớp cùng lúc trong cache RAM; không chắc
    /// đủ ô thì đi từng token (mỗi lần chỉ giữ k ô).
    fn layer_fits(&self, cx: &ChunkRun<'_>, session: &Session) -> bool {
        let cfg = &self.model.cfg;
        let unique = cfg.experts.min(cx.n.saturating_mul(cfg.top_k));
        unique <= session.expert_cache().available()
    }

    /// Chọn expert trên CPU: HC cả lô rồi `chunk_route_host`. `None` khi HC theo lô hay phép chiếu
    /// router trên card từ chối; residual chưa đổi.
    fn route_host(
        &self,
        cx: &mut ChunkRun<'_>,
        session: &mut Session,
    ) -> Result<Option<Vec<ChunkTok>>, ExpError> {
        let cfg = &self.model.cfg;
        let out = cx.split_out()?;
        if !cx.hc_lot(session, cfg, &self.lw.hc_ffn, out, cx.hc_mma)? {
            return Ok(None);
        }
        let tick = cx.tick();
        let toks = ffn::chunk_route_host(
            session,
            cfg,
            self.layer,
            &self.lw.ffn,
            (cx.xbuf, cx.injbuf, cx.ys),
            cx.n,
            &mut cx.tok_inj,
        )?;
        if toks.is_some() {
            cx.gains_from_inject();
            cx.swap_last()?;
        }
        cx.moe_t += since(tick);
        Ok(toks)
    }

    /// Bước A2: router + shared expert của cả lô trên card, một lần đợi mỗi lớp.
    fn route_lot(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
    ) -> Result<Option<(Vec<ChunkTok>, CopyGuard)>, ExpError> {
        let cfg = &self.model.cfg;
        let out = cx.split_out()?;
        let ok = cx.hc_lot(session, cfg, &self.lw.hc_ffn, out, cx.hc_mma)?;
        // Card đang chạy HC: lúc này nối K/V của lớp attention vào cache host.
        cx.kv_done(&mut seq.state, 0)?;
        if !ok {
            return Ok(None);
        }
        let tick = cx.tick();
        let guard = CopyGuard::before_shared(cx.n)?;
        let toks = ffn::chunk_route_batch(
            session,
            cfg,
            self.layer,
            &self.lw.ffn,
            (cx.xbuf, cx.injbuf, cx.ys),
            cx.n,
            &mut cx.tok_inj,
        )?;
        if toks.is_some() {
            cx.gains_from_inject();
            cx.swap_last()?;
        }
        cx.moe_t += since(tick);
        Ok(toks.map(|toks| (toks, guard)))
    }

    /// D5: lượt kiểm chạy router và expert trúng của cả lô trong một lượt xếp lệnh: HC theo lô ghi
    /// thẳng `x` cho router, đầu ra vào thẳng `ys`.
    fn route_many(
        &self,
        cx: &mut ChunkRun<'_>,
        session: &mut Session,
    ) -> Result<Option<Vec<ChunkTok>>, ExpError> {
        let cfg = &self.model.cfg;
        let out = cx.split_out()?;
        if cx.rbuf == 0 {
            cx.rbuf = cx.tmp.alloc(cx.n * 128)?;
            cx.ebuf = cx.tmp.alloc(cx.n * cx.hidden * 4)?;
        }
        if !cx.hc_lot(session, cfg, &self.lw.hc_ffn, out, false)? {
            return Ok(None);
        }
        let tick = cx.tick();
        let toks = ffn::chunk_route_many(
            session,
            cfg,
            self.layer,
            &self.lw.ffn,
            (cx.xbuf, cx.injbuf, cx.rbuf, cx.ys),
            cx.n,
            &mut cx.tok_inj,
        )?;
        if toks.is_some() {
            cx.gains_from_inject();
            cx.swap_last()?;
        }
        cx.moe_t += since(tick);
        Ok(toks)
    }

    /// Router từng token trên card. HC vẫn theo lô khi được; kết quả router đợi tới cuối lô rồi đọc
    /// một lần (M3) khi card cấp được ô cho từng token.
    fn route_tokens(
        &self,
        cx: &mut ChunkRun<'_>,
        session: &mut Session,
    ) -> Result<Vec<ChunkTok>, ExpError> {
        let (cfg, layer) = (&self.model.cfg, self.layer);
        let out = cx.mix_out()?;
        let whole = cx.hc_lot(session, cfg, &self.lw.hc_ffn, out, cx.hc_mma)?;
        let mut toks = Vec::with_capacity(cx.n);
        for t in 0..cx.n {
            crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
            let x_dev = if whole {
                let tick = cx.tick();
                let x = cx.mixed_row(t)?;
                cx.hc_t += since(tick);
                x
            } else {
                let word = llmk_env::tr!("lớp", "layer");
                let what = format_args!("HC ffn {word} {layer}");
                cx.hc_one(session, cfg, &self.lw.hc_ffn, what)?
            };
            let tick = cx.tick();
            if cx.rslots == 0 {
                // Kích thước ô router chỉ biết sau HC đầu tiên trên card.
                cx.rslot_bytes = crate::gpu::route_slot_bytes();
                if cx.rslot_bytes > 128 {
                    cx.rslots = cx.tmp.alloc(cx.n * cx.rslot_bytes)?;
                }
            }
            let defer = if cx.rslots != 0 {
                cx.rslots + (t * cx.rslot_bytes) as u64
            } else {
                0
            };
            let w = &self.lw.ffn;
            let tok = ffn::chunk_route(session, cfg, layer, w, x_dev, &mut cx.inject, defer)?;
            // Scratch đầu ra MoE bị token kế ghi đè: giữ bản sao của token này.
            crate::gpu::dev_copy(cx.ys + (t * cx.hidden * 4) as u64, tok.y, cx.hidden * 4)?;
            if defer == 0 {
                gains_of(&cx.inject, &mut cx.tok_gains[t * cx.hc..(t + 1) * cx.hc]);
            }
            toks.push(tok);
            cx.moe_t += since(tick);
        }
        if cx.rslots != 0 {
            let mut injects = vec![0f32; cx.n * cx.hc];
            ffn::chunk_collect(cfg, layer, &mut toks, cx.rslots, &mut injects)?;
            gains_rows(&injects, cx.hc, &mut cx.tok_gains, cx.hc);
        }
        Ok(toks)
    }
}
