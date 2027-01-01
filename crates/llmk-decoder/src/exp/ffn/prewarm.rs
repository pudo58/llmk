//! Nạp expert thẳng vào cache card trước khi lớp của nó chạy, qua luồng chép phụ.
//!
//! - `Prewarm`: trong lúc host đợi gom hàng PLE, cả card lẫn bộ chép PCIe đều rảnh. Sau lớp 0,
//!   expert các lớp sau vào những ô còn trống, theo lớp rồi ID, không đẩy expert nào.
//! - `load_ahead`: suốt prefill, cuối mỗi lớp nạp tiếp cho `AHEAD_LAYERS` lớp kế, đè lên expert
//!   của lớp đã xong.
//!
//! DMA chạy chồng lên lúc card tính; MoE của mỗi lớp chỉ đợi expert của lớp đó
//! (`gpu::prewarm_layer`). Router theo lô coi mọi expert là trượt và xếp kernel theo cùng thứ tự
//! dù expert đã trên card, nên phép tính không đổi.

use super::*;
use llmk_consts::decoder::exp::ffn::{AHEAD_LAYERS, PREWARM_CAP_ABOVE, PREWARM_MAX};

/// Cùng điều kiện với chép trước PF48: lô prefill lớn, expert trượt tính trên card.
pub(crate) fn prewarm_on(n: usize) -> bool {
    super::super::copy_plan::fixed_copy(n, chunk_gpu_on)
}

/// `load_ahead` chạy được: thêm điều kiện cache card chứa cùng lúc lớp đang tính, các lớp nạp
/// trước và một lớp dự phòng. Caller đã biết RAM ở chế độ preload.
pub(crate) fn ahead_on(cfg: &ExpConfig, n: usize, w: &FfnWeights) -> bool {
    prewarm_on(n)
        && crate::gpu::expert_room((AHEAD_LAYERS + 2) * cfg.experts, w.part_lens.iter().sum())
}

/// Đầu một lô có `load_ahead`: cache đủ chỗ thì các lớp chỉ đè lên expert cũ.
pub(crate) fn ahead_open(cfg: &ExpConfig) {
    crate::gpu::cap_experts((AHEAD_LAYERS + 2) * cfg.experts);
}

/// Nạp expert còn thiếu của các lớp từ `next` tới `next + AHEAD_LAYERS - 1` vào cache card, đè
/// lên expert dùng lâu nhất. Expert của các lớp kế và expert nóng cuối prompt (`heat`,
/// cho decode) được đóng dấu mới trước, nên bị đẩy sau cùng. `layers` là FFN của mọi lớp.
pub(crate) fn load_ahead(
    session: &mut Session,
    cfg: &ExpConfig,
    layers: &[&FfnWeights],
    next: usize,
    heat: &super::super::copy_plan::Heat,
) -> Result<(), ExpError> {
    use super::super::copy_plan::{ahead_stamps, layer_keys};
    let end = (next + AHEAD_LAYERS).min(layers.len());
    if next >= end {
        return Ok(());
    }
    let keep = crate::gpu::experts_held().saturating_sub(AHEAD_LAYERS * cfg.experts);
    // Bị đẩy trước tiên: expert của lớp đã xong, rồi expert còn sót của các lớp xa. Chép lại lớp xa thì chồng lên
    // lúc card tính, còn chép lại expert nóng ở cuối prompt là chờ thật.
    crate::gpu::restamp_experts(&ahead_stamps(end, layers.len(), cfg.experts));
    crate::gpu::restamp_experts(&heat.hottest(keep));
    crate::gpu::restamp_experts(&ahead_stamps(next, end, cfg.experts));
    if session.giving_ram() {
        let missing = |key: &ExpertKey| !crate::gpu::expert_cached(*key);
        let keys: Vec<_> = layer_keys(next, end - next, cfg.experts)
            .filter(missing)
            .collect();
        session.expert_cache().want(&keys);
    }
    let mut run = Prewarm::default();
    let mut held = Ok(());
    for key in layer_keys(next, end - next, cfg.experts) {
        if !crate::gpu::expert_cached(key) && session.expert_cache().contains(key) {
            held = run.hold(session, key).map(|_| ());
            if held.is_err() {
                break;
            }
        }
    }
    let sent = held.and_then(|()| run.send(session, cfg, layers));
    let done = run.finish(session);
    sent?;
    done
}

/// Lượt nạp: slot RAM giữ làm nguồn cho DMA.
#[derive(Default)]
pub(crate) struct Prewarm {
    ram: Vec<(ExpertKey, usize)>,
}

impl Prewarm {
    /// Ghi sổ và giao DMA cho các expert từ lớp `first` trở đi có trong RAM mà card chưa có, tới
    /// khi cache card hết ô trống (card lớn: đủ `PREWARM_MAX` expert). `layers` là FFN của mọi
    /// lớp.
    pub(crate) fn start(
        session: &mut Session,
        cfg: &ExpConfig,
        first: usize,
        layers: &[&FfnWeights],
    ) -> Result<Self, ExpError> {
        let mut run = Self::default();
        let picked = run.pick(session, cfg, first, layers.len());
        let sent = picked.and_then(|()| run.send(session, cfg, layers));
        if let Err(err) = sent {
            let _ = run.finish(session);
            return Err(err);
        }
        Ok(run)
    }

    /// Giữ slot RAM đã có của `key`; `fill` không chạy với khóa trúng.
    fn hold(&mut self, session: &mut Session, key: ExpertKey) -> Result<usize, ExpError> {
        let slot = session
            .expert_cache_mut()
            .acquire_fill(key, 0, |_, _| {
                Err(llmk_core::CacheError::Io(
                    llmk_env::tr!("expert rời RAM", "expert left RAM").into(),
                ))
            })
            .map_err(SessionError::from)?;
        self.ram.push((key, slot));
        Ok(slot)
    }

    /// Giữ slot RAM của các expert sẽ nạp, theo lớp rồi ID, tối đa số ô trống của card.
    fn pick(
        &mut self,
        session: &mut Session,
        cfg: &ExpConfig,
        first: usize,
        layers: usize,
    ) -> Result<(), ExpError> {
        use super::super::copy_plan::{PickStep, layer_keys, pick_step};
        let mut room = None;
        for key in layer_keys(first, layers.saturating_sub(first), cfg.experts) {
            if crate::gpu::expert_cached(key) || !session.expert_cache().contains(key) {
                continue;
            }
            let slot = self.hold(session, key)?;
            let room = *room.get_or_insert_with(|| {
                let bytes = session.expert_cache().bytes(slot).map_or(0, <[u8]>::len);
                let free = crate::gpu::expert_free_slots(bytes);
                if free > PREWARM_CAP_ABOVE {
                    PREWARM_MAX
                } else {
                    free
                }
            });
            match pick_step(self.ram.len(), room) {
                PickStep::More => {}
                PickStep::Stop => return Ok(()),
                PickStep::UndoLastAndStop => {
                    let (_, slot) = self.ram.pop().expect("vừa thêm");
                    let _ = session.expert_cache_mut().release(slot);
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Ghi sổ các expert đang giữ rồi giao từng lớp cho luồng phụ. Card hết chỗ thì dừng; expert
    /// còn lại đi đường trượt như thường.
    fn send(
        &self,
        session: &Session,
        cfg: &ExpConfig,
        layers: &[&FfnWeights],
    ) -> Result<(), ExpError> {
        let keys: Vec<ExpertKey> = self.ram.iter().map(|held| held.0).collect();
        session.expert_cache().want(&keys);
        for group in self.ram.chunk_by(|a, b| a.0.layer == b.0.layer) {
            let layer = group[0].0.layer as usize;
            let w = layers[layer];
            let mut direct = Vec::with_capacity(group.len());
            let mut all: Result<bool, ExpError> = Ok(true);
            for &(key, slot) in group {
                all = session
                    .expert_cache()
                    .bytes(slot)
                    .map_err(|err| SessionError::from(err).into())
                    .and_then(|blob| {
                        let job = crate::gpu::ExpertJob {
                            key,
                            blob,
                            part_lens: &w.part_lens,
                            types: w.types,
                            hidden: cfg.hidden,
                            intermediate: cfg.ffn,
                        };
                        Ok(crate::gpu::prewarm_expert(&job, &mut direct)?)
                    });
                if !matches!(all, Ok(true)) {
                    break;
                }
            }
            // Ô đã vào sổ phải có byte, kể cả khi expert sau nó lỗi.
            crate::gpu::prewarm_kick(layer, &direct)?;
            if !all? {
                break;
            }
        }
        Ok(())
    }

    /// Thả slot RAM nguồn. Preload không bao giờ thu hồi slot (`Session::preloaded_experts`), nên
    /// thả ngay trong lúc DMA còn đọc; chế độ LRU thì đợi DMA xong.
    pub(crate) fn finish(self, session: &mut Session) -> Result<(), ExpError> {
        let preload = session.plan().file.decision.mode == llmk_core::ExpertMode::Preload;
        let waited = if preload {
            Ok(())
        } else {
            crate::gpu::copy_wait()
        };
        for (_, slot) in self.ram {
            let _ = session.expert_cache_mut().release(slot);
        }
        waited?;
        Ok(())
    }
}

/// Lô ngắn không nạp trước: xếp lại thứ tự đẩy sau mỗi lớp. Đi trước là expert nguội của các lớp đã xong, rồi expert
/// nóng của chúng (`heat`), sau cùng là expert của các lớp từ `next`, mà nếu bị đẩy thì sắp phải chép lại.
pub(crate) fn keep_later(cfg: &ExpConfig, next: usize, heat: &super::super::copy_plan::Heat) {
    use super::super::copy_plan::ahead_stamps;
    let keep = crate::gpu::experts_held().saturating_sub(cfg.experts);
    crate::gpu::restamp_experts(&heat.hottest(keep));
    crate::gpu::restamp_experts(&ahead_stamps(next, cfg.n_layers, cfg.experts));
}
