//! Phiên suy luận: mở GGUF, chạy planner, giữ cache expert và gather hàng.

mod catalog;
mod error;

use std::path::Path;

pub use catalog::ExpertCatalog;
pub use error::SessionError;

use crate::cache::{ExpertCache, ExpertKey, RowCache, gather_rows_cached};
use crate::gguf::{GgufIndex, TensorClass, TensorInfo, open};
use crate::hot_pool::HotPool;
use crate::io::FileReader;
use crate::plan::{FilePlan, plan_file};

#[derive(Clone, Debug)]
pub struct SessionPlan {
    pub ram_bytes: u64,
    pub state_bytes: u64,
    pub file: FilePlan,
}

/// Runtime một model: reader đĩa, cache expert theo `plan`, chỉ mục tensor.
pub struct Session {
    index: GgufIndex,
    plan: SessionPlan,
    catalog: Option<ExpertCatalog>,
    expert_cache: ExpertCache<FileReader>,
    row_cache: RowCache,
    hot_pool: HotPool,
}

impl Session {
    pub fn open(path: &Path, ram_bytes: u64, state_bytes: u64) -> Result<Self, SessionError> {
        let index = open(path)?;
        let file = plan_file(&index, ram_bytes, state_bytes)?;
        if !file.decision.can_run() {
            return Err(SessionError::CannotRun {
                shortfall_bytes: file.decision.shortfall_bytes,
                expert_shortfall_bytes: file.decision.expert_shortfall_bytes,
            });
        }
        let catalog = if file.expert_read_if_all_miss.is_some() {
            Some(ExpertCatalog::build(&index, &file)?)
        } else {
            None
        };
        let slots = usize::try_from(file.decision.slots).map_err(|_| {
            SessionError::ExpertLayout("quá nhiều slot cache expert".into())
        })?;
        let mut reader = FileReader::open(path)?;
        let hot_pool = HotPool::load(&mut reader, &index)?;
        let expert_cache = ExpertCache::new(reader, slots);
        let row_cache = RowCache::new(file.decision.ngram_cache_bytes);
        Ok(Self {
            index,
            plan: SessionPlan {
                ram_bytes,
                state_bytes,
                file,
            },
            catalog,
            expert_cache,
            row_cache,
            hot_pool,
        })
    }

    pub fn index(&self) -> &GgufIndex {
        &self.index
    }

    pub fn plan(&self) -> &SessionPlan {
        &self.plan
    }

    pub fn expert_cache(&self) -> &ExpertCache<FileReader> {
        &self.expert_cache
    }

    pub fn expert_cache_mut(&mut self) -> &mut ExpertCache<FileReader> {
        &mut self.expert_cache
    }

    pub fn row_cache(&self) -> &RowCache {
        &self.row_cache
    }

    pub fn row_cache_mut(&mut self) -> &mut RowCache {
        &mut self.row_cache
    }

    pub fn hot_pool(&self) -> &HotPool {
        &self.hot_pool
    }

    /// Byte tensor resident đã nạp lúc mở phiên.
    pub fn resident_tensor(&self, name: &str) -> Result<&[u8], SessionError> {
        self.hot_pool.tensor(name).ok_or_else(|| {
            SessionError::ExpertLayout(format!("tensor resident không có trong HotPool: {name}"))
        })
    }

    pub fn catalog(&self) -> Result<&ExpertCatalog, SessionError> {
        self.catalog.as_ref().ok_or_else(|| {
            SessionError::ExpertLayout("model không có expert routed để cache".into())
        })
    }

    /// Giữ expert trong cache, gọi `f` với byte đã nạp, rồi nhả slot.
    pub fn with_expert<R>(
        &mut self,
        key: ExpertKey,
        f: impl FnOnce(&[u8]) -> Result<R, SessionError>,
    ) -> Result<R, SessionError> {
        let catalog = self.catalog.as_ref().ok_or_else(|| {
            SessionError::ExpertLayout("model không có expert routed để cache".into())
        })?;
        let len = catalog.per_expert_bytes;
        let slot = self.expert_cache.acquire_fill(key, len, |reader, buf| {
            catalog.read_expert(reader, key, buf)
        })?;
        let bytes = self.expert_cache.bytes(slot)?;
        let out = f(bytes)?;
        self.expert_cache.release(slot)?;
        Ok(out)
    }

    /// Đọc các hàng của tensor gather/n-gram theo chỉ số hàng (trục cuối ggml).
    pub fn gather_tensor_rows(
        &mut self,
        name: &str,
        row_indices: &[u32],
        dst: &mut [u8],
    ) -> Result<u64, SessionError> {
        let tensor = self
            .tensor_named(name)?
            .ok_or_else(|| SessionError::ExpertLayout(format!("không thấy tensor {name}")))?;
        match tensor.class {
            TensorClass::Gather | TensorClass::Ngram => {}
            _ => {
                return Err(SessionError::ExpertLayout(format!(
                    "tensor {} không phải gather/ngram",
                    tensor.name
                )));
            }
        }
        let axis = tensor
            .dims
            .last()
            .copied()
            .filter(|n| *n > 0)
            .ok_or_else(|| SessionError::ExpertLayout("tensor không có chiều gather".into()))?;
        let row_bytes = tensor
            .nbytes
            .checked_div(axis)
            .ok_or_else(|| SessionError::ExpertLayout("kích thước hàng không nguyên".into()))?;
        let base = self
            .index
            .data_start
            .checked_add(tensor.offset)
            .ok_or_else(|| SessionError::ExpertLayout("offset tensor tràn".into()))?;
        let moved = gather_rows_cached(
            &mut self.row_cache,
            self.expert_cache.reader_mut(),
            base,
            row_bytes,
            row_indices,
            dst,
        )?;
        Ok(moved)
    }

    fn tensor_named(&self, name: &str) -> Result<Option<&TensorInfo>, SessionError> {
        Ok(self.index.tensors.iter().find(|t| t.name == name))
    }

    /// Forward một token qua graph model **không** chạy ở lớp này.
    ///
    /// Dùng `llmk_qwen4::QwenForwardSession::step_token` hoặc `GreedyDecoder::step_token`
    /// sau `Session::open` trong crate qwen4.
    pub fn step_token(&mut self, _token_id: u32) -> Result<(), SessionError> {
        Err(SessionError::ForwardPending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, OutValue, TensorOut, write_gguf};
    #[test]
    fn session_opens_and_loads_expert_through_cache() {
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(1)),
            ("llama.expert_count".into(), OutValue::U32(4)),
            ("llama.expert_used_count".into(), OutValue::U32(1)),
        ];
        let mut expert_data = vec![0u8; 800];
        for e in 0..4u8 {
            expert_data[e as usize * 200] = e + 1;
        }
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 10],
                ty: GgmlType::F32,
                data: vec![0; 160],
            },
            TensorOut {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![200],
                ty: GgmlType::F32,
                data: expert_data,
            },
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-session-open-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mut session = Session::open(&path, 10_000, 0).unwrap();
        let first = session
            .with_expert(
                ExpertKey {
                    layer: 0,
                    expert: 1,
                },
                |buf| Ok(buf[0]),
            )
            .unwrap();
        assert_eq!(first, 2);
        let again = session
            .with_expert(
                ExpertKey {
                    layer: 0,
                    expert: 1,
                },
                |buf| Ok(buf[0]),
            )
            .unwrap();
        assert_eq!(again, 2);
        assert_eq!(session.expert_cache().read_count(), 1);
        assert!(session.resident_tensor("token_embd.weight").is_err());
        let err = session.step_token(7).unwrap_err();
        assert!(matches!(err, SessionError::ForwardPending));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn session_gather_reuses_row_cache() {
        let mut rows = vec![0u8; 64];
        for r in 0..4u8 {
            rows[r as usize * 16] = r;
        }
        let tensors = vec![TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![4, 4],
            ty: GgmlType::F32,
            data: rows,
        }];
        let bytes = write_gguf(&[], &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-session-gather-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mut session = Session::open(&path, 10_000, 0).unwrap();
        let mut buf = [0u8; 16];
        let moved = session
            .gather_tensor_rows("token_embd.weight", &[2], &mut buf)
            .unwrap();
        assert_eq!(moved, 16);
        assert_eq!(buf[0], 2);
        let moved_again = session
            .gather_tensor_rows("token_embd.weight", &[2], &mut buf)
            .unwrap();
        assert_eq!(moved_again, 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn session_rejects_when_resident_overflows_ram() {
        let tensors = vec![TensorOut {
            name: "output.weight".into(),
            dims: vec![500],
            ty: GgmlType::F32,
            data: vec![0; 2000],
        }];
        let bytes = write_gguf(&[], &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-session-ram-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let out = Session::open(&path, 1000, 0);
        let _ = std::fs::remove_file(&path);
        assert!(matches!(out, Err(SessionError::CannotRun { .. })));
    }
}