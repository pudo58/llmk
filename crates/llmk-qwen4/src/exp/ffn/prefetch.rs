//! PF48: chép trước expert lớp kế trong lúc card tính attention của lớp đó.
//!
//! Cuối MoE lớp L, luồng phụ chép vào một vùng VRAM riêng các expert lớp L+1 đã nằm trong RAM
//! mà card chưa có, theo thứ tự ID. Sổ cache card không đổi: tới MoE lớp L+1 chúng vẫn là cache
//! trượt, nạp vào đúng ô như cũ, chỉ có lệnh chép đi từ vùng đó thay vì từ RAM.

use super::*;

/// Lô prefill đủ lớn, đi đường DMA có mốc cố định, và cache card đủ chỗ cho vài lớp.
pub(crate) fn prefetch_on(cfg: &ExpConfig, n: usize, w: &FfnWeights) -> bool {
    n >= 1024
        && llmk_env::GPU_PREFETCH.on()
        && llmk_env::GPU_SHARED_DMA.on()
        && chunk_gpu_on()
        && !chunk_gemm_on()
        && crate::gpu::dense_stage() >= 7
        && crate::gpu::expert_room(4 * cfg.experts, w.part_lens.iter().sum())
}

/// Lần chép trước đang chạy: slot RAM giữ làm nguồn tới khi luồng phụ xếp xong.
pub(crate) struct Prefetch {
    ram: Vec<usize>,
}

impl Prefetch {
    /// Giao cho luồng phụ tối đa `LLMK_GPU_PREFETCH_MAX` expert của `layer` có trong RAM mà
    /// card chưa có. `None` khi không có expert nào hoặc thiếu VRAM cho vùng chép trước.
    pub(crate) fn start(
        session: &mut Session,
        cfg: &ExpConfig,
        layer: usize,
        w: &FfnWeights,
    ) -> Result<Option<Self>, ExpError> {
        // Chép trước cả lớp thì DMA (chậm hơn khi chung đường với attention) chưa xong lúc
        // MoE cần; giới hạn số expert để phần còn lại đi đường cũ, chồng lên lúc card tính.
        let keys: Vec<ExpertKey> = (0..cfg.experts as u32)
            .map(|expert| ExpertKey {
                layer: layer as u32,
                expert,
            })
            .filter(|&k| !crate::gpu::expert_cached(k) && session.expert_cache().contains(k))
            .take(llmk_env::GPU_PREFETCH_MAX.parse::<usize>().unwrap_or(128))
            .collect();
        if keys.is_empty() {
            return Ok(None);
        }
        let mut run = Self {
            ram: Vec::with_capacity(keys.len()),
        };
        // Chỉ giữ slot đã có: `fill` không chạy với khóa trúng.
        for &key in &keys {
            let got = session.expert_cache_mut().acquire_fill(key, 0, |_, _| {
                Err(llmk_core::CacheError::Io("expert rời RAM".into()))
            });
            match got {
                Ok(slot) => run.ram.push(slot),
                Err(err) => {
                    run.release(session);
                    return Err(SessionError::from(err).into());
                }
            }
        }
        // Chỉ chép phần card dùng (gate, up, down), như `insert_expert`.
        let used: usize = w.part_lens.iter().sum();
        let mut srcs = Vec::with_capacity(keys.len());
        for (&key, &slot) in keys.iter().zip(&run.ram) {
            match session.expert_cache().bytes(slot) {
                Ok(blob) if blob.len() >= used => srcs.push((key, &blob[..used])),
                Ok(_) => break,
                Err(err) => {
                    run.release(session);
                    return Err(SessionError::from(err).into());
                }
            }
        }
        let sent = crate::gpu::prefetch_kick(&srcs);
        drop(srcs);
        match sent {
            Ok(n) if n > 0 => Ok(Some(run)),
            Ok(_) => {
                run.release(session);
                Ok(None)
            }
            Err(err) => {
                let _ = crate::gpu::prefetch_join();
                run.release(session);
                Err(err.into())
            }
        }
    }

    /// Đợi luồng phụ xếp xong rồi thả slot RAM.
    pub(crate) fn finish(mut self, session: &mut Session) -> Result<(), ExpError> {
        let joined = crate::gpu::prefetch_join();
        self.release(session);
        joined?;
        Ok(())
    }

    fn release(&mut self, session: &mut Session) {
        for slot in self.ram.drain(..) {
            let _ = session.expert_cache_mut().release(slot);
        }
    }
}
