//! Token decode tiếp sức: luồng này xếp lệnh của mọi lớp, luồng phụ tính expert trượt trên CPU.

use super::super::ple::PleToken;
use super::flow::{FlowLayers, FlowToken};
use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

mod pause;
use pause::Pause;

/// Luồng phụ của `ExpModel`, tạo ở token tiếp sức đầu tiên.
#[derive(Default)]
pub(super) struct RelayThread {
    side: std::sync::Mutex<Option<llmk_cpu::SideThread>>,
    /// Số token tiếp sức đã chạy, cho `LLMK_RELAY_STALL`.
    count: AtomicU64,
    /// Nghỉ một thời gian sau khi CPU trả lời quá chậm.
    pause: Pause,
    /// Token vừa lỗi vì trả lời chậm, decoder chưa biết.
    late: AtomicBool,
}

/// `true` một lần sau token lỗi vì CPU trả lời chậm. Trạng thái chuỗi đã hỏng, nhưng
/// `ExpSequence::tokens` vẫn là các token trước token đó, đủ để dựng lại.
pub(crate) fn relay_late(exp: &ExpModel) -> bool {
    exp.relay.late.swap(false, Ordering::Relaxed)
}

/// Sau `relay_late`: decoder phải nạp lại `tokens` token để dựng lại chuỗi.
pub(crate) fn relay_cost(exp: &ExpModel, tokens: usize) {
    exp.relay.pause.cost(tokens);
}

/// (đang nghỉ, số lượt tiếp sức đã chạy).
#[cfg(test)]
pub(crate) fn relay_state(exp: &ExpModel) -> (bool, u64) {
    (
        exp.relay.pause.on(),
        exp.relay.count.load(Ordering::Relaxed),
    )
}

/// Byte của expert đang nằm trong RAM.
pub(crate) type RamView<'a> = &'a (dyn Fn(llmk_core::ExpertKey) -> Option<&'a [u8]> + Sync);

/// Các bước của token tiếp sức trên `ExpModel`.
pub(super) trait RelaySteps {
    /// Model và RAM cho phép tiếp sức: mọi lớp chọn expert trên card, mọi expert nằm yên trong RAM, và
    /// không đang nghỉ vì CPU vừa nghẽn.
    fn relay_ready(&self, session: &Session) -> bool;

    /// Một token đường thường vừa xong trong `spent`. Đang nghỉ thì tính vào thời gian chờ chạy lại.
    fn relay_wait(&self, spent: std::time::Duration);

    /// Mọi lớp của một token, residual đã ở trên card. `None`: chưa xếp gì, caller đi đường thường.
    /// Lỗi giữa chừng để trạng thái dở như đường thường.
    fn step_relay(
        &self,
        flow: &mut FlowToken,
        seq: &mut ExpSequence,
        session: &Session,
        ple: Option<&PleToken>,
    ) -> Result<Option<Vec<f32>>, ExpError>;

    /// Chạy `queue` (xếp lệnh cho card, rồi đợi lần cuối) trên luồng này trong lúc luồng phụ chạy
    /// `serve` trong pool GEMV với `slots` hộp thư. Hộp thư còn mở khi trả `Some`; caller gọi
    /// `relay_end` sau khi ghi sổ. `None`: chưa xếp gì.
    fn relay_run<T>(
        &self,
        session: &Session,
        slots: usize,
        serve: impl FnMut(RamView<'_>, crate::gpu::RelayPort, &AtomicBool) -> Result<(), ExpError>
        + Send,
        queue: impl FnOnce() -> Result<T, ExpError>,
    ) -> Result<Option<T>, ExpError>;

    /// Xếp lệnh của mọi lớp rồi đợi `mixed` đầu ra, là lần đợi cuối của token.
    fn relay_layers(
        &self,
        flow: &mut FlowToken,
        seq: &mut ExpSequence,
        session: &Session,
        ple: Option<&PleToken>,
    ) -> Result<Vec<f32>, ExpError>;

    /// Nối K/V mới, rồi ghi sổ cache card của mọi lớp theo thứ tự.
    fn relay_finish(
        &self,
        flow: &FlowToken,
        seq: &mut ExpSequence,
        session: &Session,
    ) -> Result<(), ExpError>;
}

impl RelaySteps for ExpModel {
    fn relay_ready(&self, session: &Session) -> bool {
        !self.relay.pause.on()
            && session.plan().file.decision.mode == llmk_core::ExpertMode::Preload
            && self
                .weights
                .layers
                .iter()
                .all(|lw| super::super::ffn::relay_fits(&self.cfg, &lw.ffn))
    }

    fn relay_wait(&self, spent: std::time::Duration) {
        // Chế độ tất định: lúc chạy lại phụ thuộc đồng hồ, nên nghỉ tới hết phiên.
        if self.relay.pause.on() && !llmk_env::DETERMINISTIC.on() && self.relay.pause.waited(spent)
        {
            llmk_env::say!(
                "llmk: CPU đã trôi chảy, bật lại tiếp sức",
                "llmk: CPU is keeping up again, relay turned back on"
            );
        }
    }

    fn step_relay(
        &self,
        flow: &mut FlowToken,
        seq: &mut ExpSequence,
        session: &Session,
        ple: Option<&PleToken>,
    ) -> Result<Option<Vec<f32>>, ExpError> {
        let cfg = &self.cfg;
        let layers = &self.weights.layers;
        let sparse: Vec<usize> = (0..cfg.n_layers)
            .filter(|&layer| {
                matches!(&layers[layer].block, BlockWeights::Attn(w)
                    if super::super::attn::relay_kind(cfg, &seq.state, layer, w, 0) == Some(true))
            })
            .collect();
        let mut picks = super::super::attn::Picks::take(&mut seq.state, sparse.into_iter());
        let ran = self.relay_run(
            session,
            cfg.n_layers,
            |ram, port, stop| {
                super::super::ffn::relay_serve(ram, cfg, layers, port, &mut picks, stop)
            },
            || self.relay_layers(flow, seq, session, ple),
        );
        picks.put_back(&mut seq.state);
        let Some(mixed) = ran? else {
            return Ok(None);
        };
        let done = self.relay_finish(flow, seq, session);
        crate::gpu::relay_end();
        done.map(|()| Some(mixed))
    }

    fn relay_run<T>(
        &self,
        session: &Session,
        slots: usize,
        mut serve: impl FnMut(RamView<'_>, crate::gpu::RelayPort, &AtomicBool) -> Result<(), ExpError>
        + Send,
        queue: impl FnOnce() -> Result<T, ExpError>,
    ) -> Result<Option<T>, ExpError> {
        let mut thread = self.relay.side.lock().unwrap_or_else(|e| e.into_inner());
        let side = match thread.as_mut() {
            Some(side) => side,
            None => match llmk_cpu::SideThread::new("llmk-relay") {
                Ok(side) => thread.insert(side),
                Err(_) => return Ok(None),
            },
        };
        let Some(port) = crate::gpu::relay_begin(slots) else {
            return Ok(None);
        };
        let stop = AtomicBool::new(false);
        let mut served = Ok(());
        let cache = session.expert_cache();
        let queued = llmk_cpu::WorkerPool::with_current(|pool| {
            let ram = |key| cache.peek(key);
            let stall = llmk_env::RELAY_STALL.parse::<u64>()
                == Some(self.relay.count.fetch_add(1, Ordering::Relaxed) + 1);
            let mut serve = || serve(&ram, port, &stop);
            side.scope(
                || {
                    if stall {
                        std::thread::sleep(std::time::Duration::from_secs(4));
                    }
                    served = match pool {
                        Some(pool) => pool.install(serve),
                        None => serve(),
                    }
                },
                || {
                    let run = queue();
                    if run.is_err() {
                        // Card có thể không bao giờ ghi các hộp thư còn lại.
                        stop.store(true, Ordering::Relaxed);
                    }
                    run
                },
            )
        });
        let out = queued.and_then(|out| {
            served?;
            if port.late() {
                self.relay.pause.start();
                self.relay.late.store(true, Ordering::Relaxed);
                return Err(ExpError::Layout(
                    llmk_env::tr!("CPU không kịp trả expert cho card trong 1 giây: máy đang thiếu RAM hoặc quá tải", "CPU did not return experts to the card within 1 second: the machine is short of RAM or overloaded")
                        .into(),
                ));
            }
            self.relay.pause.relayed();
            Ok(Some(out))
        });
        if out.is_err() {
            crate::gpu::relay_end();
        }
        out
    }

    fn relay_layers(
        &self,
        flow: &mut FlowToken,
        seq: &mut ExpSequence,
        session: &Session,
        ple: Option<&PleToken>,
    ) -> Result<Vec<f32>, ExpError> {
        let cfg = &self.cfg;
        let mut inject = vec![0f32; cfg.hc];
        let mut gains = vec![0f32; cfg.hc];
        for (layer, lw) in self.weights.layers.iter().enumerate() {
            if let Some(pw) = &lw.ple {
                let ple = ple.ok_or_else(|| {
                    ExpError::Layout(llmk_env::tr!("thiếu PLE", "missing PLE").into())
                })?;
                // Card tính các lớp trước trong lúc hàng PLE còn đang đọc.
                crate::gpu::flow_push()?;
                let ple = ple.get(session, cfg)?;
                let (key, value) = super::super::ple::token_kv(session, cfg, pw, ple)?;
                crate::gpu::res_read(&mut seq.state.residual)?;
                super::super::ple::apply_kv(cfg, &mut seq.state, pw, &key, &value)?;
                crate::gpu::res_write(&seq.state.residual)?;
            }
            let x = hc_dev(session, cfg, &lw.hc_attn, true)?.ok_or_else(|| {
                ExpError::Layout(llmk_env::text!(
                    "HC lớp {layer} rời card",
                    "HC layer {layer} left the card"
                ))
            })?;
            match self.block_dev(flow, session, &mut seq.state, layer, x, &mut inject)? {
                Some((y, true)) => crate::gpu::flow_combine(y, lw.block.out_bias(), cfg.hidden)?,
                Some((y, false)) => {
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(y, None, lw.block.out_bias(), &gains, cfg.hidden)?;
                }
                None => {
                    return Err(ExpError::Layout(llmk_env::text!(
                        "khối lớp {layer} rời card",
                        "block layer {layer} left the card"
                    )));
                }
            }
            let x = hc_dev(session, cfg, &lw.hc_ffn, true)?.ok_or_else(|| {
                ExpError::Layout(llmk_env::text!(
                    "HC ffn lớp {layer} rời card",
                    "HC ffn layer {layer} left the card"
                ))
            })?;
            if !self.ffn_flow(flow, session, layer, x)? {
                return Err(ExpError::Layout(llmk_env::text!(
                    "router lớp {layer} rời card",
                    "router layer {layer} left the card"
                )));
            }
        }
        hc_dev(session, cfg, &self.weights.head, false)?.ok_or_else(|| {
            ExpError::Layout(llmk_env::tr!("HC đầu ra rời card", "output HC left the card").into())
        })?;
        let mut mixed = vec![0f32; cfg.hidden];
        crate::gpu::flow_close()?;
        crate::gpu::mix_ahead(&mut mixed)?;
        Ok(mixed)
    }

    fn relay_finish(
        &self,
        flow: &FlowToken,
        seq: &mut ExpSequence,
        session: &Session,
    ) -> Result<(), ExpError> {
        seq.admission.clock += 1;
        let routes = self.flow_read(&mut seq.state);
        for &layer in flow.moe_layers() {
            let rb = routes.get(layer).ok_or_else(|| {
                ExpError::Layout(
                    llmk_env::tr!(
                        "thiếu kết quả router của token",
                        "missing router result for the token"
                    )
                    .into(),
                )
            })?;
            super::super::ffn::relay_settle(
                session,
                &self.cfg,
                layer,
                &self.weights.layers[layer].ffn,
                rb,
                seq.decode_cache.as_mut(),
                &mut seq.admission,
            )?;
        }
        Ok(())
    }
}
