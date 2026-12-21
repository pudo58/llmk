//! Nạp sẵn expert các lớp đầu vào ô trống của cache card trong lúc host đợi gom hàng PLE.
//!
//! Suốt quãng gom PLE (đọc ngẫu nhiên SSD) cả card lẫn bộ chép PCIe đều rảnh. Sau lớp 0, host
//! ghi sổ expert lớp 1, 2, ... theo thứ tự ID vào các ô còn trống, không đẩy expert nào, rồi
//! giao DMA cho luồng chép phụ. Tới MoE các lớp đó expert đã trên card nên bỏ lệnh chép; phép
//! tính và thứ tự cộng không đổi. Expert nạp sẵn mà lớp không dùng giữ dấu LRU cũ nên bị đẩy
//! trước, như ô trống của đường cũ.

use super::*;

/// Cùng điều kiện với chép trước PF48: lô prefill lớn, đường DMA có mốc cố định.
pub(crate) fn prewarm_on(n: usize) -> bool {
    super::super::copy_plan::fixed_copy(n, chunk_gpu_on, crate::gpu::dense_stage)
}

/// Lượt nạp sẵn đang chạy: slot RAM giữ làm nguồn tới khi DMA xong.
pub(crate) struct Prewarm {
    ram: Vec<(ExpertKey, usize)>,
}

impl Prewarm {
    /// Ghi sổ và giao DMA cho các expert của `layers` (lớp `first`, `first + 1`, ...) có trong
    /// RAM mà card chưa có, tới khi cache card hết ô trống (card lớn: đủ `PREWARM_MAX` expert).
    pub(crate) fn start(
        session: &mut Session,
        cfg: &ExpConfig,
        first: usize,
        layers: &[&FfnWeights],
    ) -> Result<Self, ExpError> {
        let mut run = Self { ram: Vec::new() };
        let picked = run.pick(session, cfg, first, layers);
        let sent = picked.and_then(|()| run.send(session, cfg, first, layers));
        if let Err(err) = sent {
            // Lệnh chép đã xếp còn đọc slot RAM nguồn.
            let _ = crate::gpu::prewarm_fence();
            let _ = crate::gpu::copy_wait();
            run.release(session);
            return Err(err);
        }
        Ok(run)
    }

    /// Giữ slot RAM của các expert sẽ nạp, theo lớp rồi ID, tối đa số ô trống của card.
    fn pick(
        &mut self,
        session: &mut Session,
        cfg: &ExpConfig,
        first: usize,
        layers: &[&FfnWeights],
    ) -> Result<(), ExpError> {
        use super::super::copy_plan::{PickStep, layer_keys, pick_step};
        let mut room = None;
        for key in layer_keys(first, layers.len(), cfg.experts) {
            if crate::gpu::expert_cached(key) || !session.expert_cache().contains(key) {
                continue;
            }
            // Chỉ lấy slot đã có: `fill` không chạy với khóa trúng.
            let slot = session
                .expert_cache_mut()
                .acquire_fill(key, 0, |_, _| {
                    Err(llmk_core::CacheError::Io("expert rời RAM".into()))
                })
                .map_err(SessionError::from)?;
            self.ram.push((key, slot));
            let room = *room.get_or_insert_with(|| {
                let bytes = session.expert_cache().bytes(slot).map_or(0, <[u8]>::len);
                use llmk_consts::decoder::exp::ffn::{PREWARM_CAP_ABOVE, PREWARM_MAX};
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

    /// Ghi sổ từng expert đã chọn rồi giao lô DMA cho luồng phụ.
    fn send(
        &self,
        session: &Session,
        cfg: &ExpConfig,
        first: usize,
        layers: &[&FfnWeights],
    ) -> Result<(), ExpError> {
        let mut direct = Vec::with_capacity(self.ram.len());
        for &(key, slot) in &self.ram {
            let w = layers[key.layer as usize - first];
            let blob = session
                .expert_cache()
                .bytes(slot)
                .map_err(SessionError::from)?;
            let job = crate::gpu::ExpertJob {
                key,
                blob,
                part_lens: &w.part_lens,
                types: w.types,
                hidden: cfg.hidden,
                intermediate: cfg.ffn,
            };
            if !crate::gpu::prewarm_expert(&job, &mut direct)? {
                break;
            }
        }
        crate::gpu::prewarm_kick(&direct)?;
        Ok(())
    }

    /// Cho stream chép đợi DMA của lượt nạp, đợi nó xong rồi thả slot RAM nguồn.
    pub(crate) fn finish(mut self, session: &mut Session) -> Result<(), ExpError> {
        let fenced = crate::gpu::prewarm_fence();
        let waited = crate::gpu::copy_wait();
        self.release(session);
        fenced?;
        waited?;
        Ok(())
    }

    fn release(&mut self, session: &mut Session) {
        for (_, slot) in self.ram.drain(..) {
            let _ = session.expert_cache_mut().release(slot);
        }
    }
}
