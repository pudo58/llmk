use std::collections::BTreeMap;

use crate::cache::{CacheError, ExpertKey, RandomRead};
use crate::gguf::{GgufIndex, TensorClass};
use crate::plan::{ExpertUnit, FilePlan, PlanError};

use super::error::SessionError;

#[derive(Clone, Debug)]
struct LayerSlices {
    /// Mỗi tensor expert trên lớp: (offset file tuyệt đối của expert 0, byte mỗi expert).
    parts: Vec<(u64, usize)>,
}

#[derive(Clone, Debug)]
pub struct ExpertCatalog {
    pub per_expert_bytes: usize,
    pub experts_per_layer: u32,
    by_layer: BTreeMap<u32, LayerSlices>,
}

impl ExpertCatalog {
    pub fn build(index: &GgufIndex, plan: &FilePlan) -> Result<Self, SessionError> {
        if plan.unit != ExpertUnit::PerExpert {
            return Err(SessionError::ExpertLayout(
                "session chỉ hỗ trợ metadata PerExpert (llama.block_count × expert_count)".into(),
            ));
        }
        let experts_per_layer = index
            .meta_u64_any(&["llama.expert_count", "qwen4.expert_count"])
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| SessionError::ExpertLayout("thiếu llama.expert_count".into()))?;
        let expert_bytes = expert_bytes_in_file(index);
        if expert_bytes == 0 {
            return Err(SessionError::ExpertLayout("file không có tensor expert".into()));
        }
        let layers = index
            .meta_u64_any(&["llama.block_count", "qwen4.block_count"])
            .ok_or_else(|| SessionError::ExpertLayout("thiếu llama.block_count".into()))?;
        let expert_slots = layers
            .checked_mul(experts_per_layer as u64)
            .ok_or(PlanError::Overflow)?;
        if expert_slots == 0 || !expert_bytes.is_multiple_of(expert_slots) {
            return Err(SessionError::ExpertLayout(
                "tổng byte expert không chia đều cho block_count × expert_count".into(),
            ));
        }
        let per_expert_file = expert_bytes / expert_slots;
        let per_expert_bytes = usize::try_from(per_expert_file)
            .map_err(|_| SessionError::ExpertLayout("expert quá lớn".into()))?;

        let mut by_layer: BTreeMap<u32, LayerSlices> = BTreeMap::new();
        for tensor in &index.tensors {
            if tensor.class != TensorClass::Expert {
                continue;
            }
            let Some(layer) = layer_from_tensor_name(&tensor.name) else {
                continue;
            };
            if !tensor.nbytes.is_multiple_of(experts_per_layer as u64) {
                return Err(SessionError::ExpertLayout(format!(
                    "tensor {} không chia hết cho {experts_per_layer} expert",
                    tensor.name
                )));
            }
            let slice = (tensor.nbytes / experts_per_layer as u64) as usize;
            let base = index
                .data_start
                .checked_add(tensor.offset)
                .ok_or(PlanError::Overflow)?;
            by_layer
                .entry(layer)
                .or_insert(LayerSlices { parts: Vec::new() })
                .parts
                .push((base, slice));
        }
        if by_layer.is_empty() {
            return Err(SessionError::ExpertLayout(
                "không tìm được lớp nào từ tên tensor expert".into(),
            ));
        }
        for slices in by_layer.values_mut() {
            slices.parts.sort_by_key(|part| part.0);
        }
        let summed: usize = by_layer
            .values()
            .next()
            .map(|l| l.parts.iter().map(|(_, s)| s).sum())
            .unwrap_or(0);
        if summed != per_expert_bytes {
            return Err(SessionError::ExpertLayout(format!(
                "một expert {per_expert_bytes} byte nhưng tổng lát trên lớp là {summed}"
            )));
        }
        for slices in by_layer.values() {
            let layer_sum: usize = slices.parts.iter().map(|(_, s)| s).sum();
            if layer_sum != per_expert_bytes {
                return Err(SessionError::ExpertLayout(format!(
                    "lớp không đồng nhất: cần {per_expert_bytes}, gặp {layer_sum}"
                )));
            }
        }
        let _ = &plan.decision;
        Ok(Self {
            per_expert_bytes,
            experts_per_layer,
            by_layer,
        })
    }

    /// Byte mỗi lát tensor expert trên lớp (gate, up, down, …) theo thứ tự offset tăng dần.
    pub fn part_byte_lens(&self, layer: u32) -> Result<Vec<usize>, SessionError> {
        let slices = self.by_layer.get(&layer).ok_or_else(|| {
            SessionError::ExpertLayout(format!("không có expert ở lớp {layer}"))
        })?;
        Ok(slices.parts.iter().map(|(_, len)| *len).collect())
    }

    pub fn read_expert<R: RandomRead>(
        &self,
        reader: &mut R,
        key: ExpertKey,
        dst: &mut [u8],
    ) -> Result<(), CacheError> {
        if dst.len() != self.per_expert_bytes {
            return Err(CacheError::Io("độ dài buffer expert không khớp".into()));
        }
        let slices = self.by_layer.get(&key.layer).ok_or_else(|| {
            CacheError::Io(format!("không có expert ở lớp {}", key.layer))
        })?;
        if key.expert >= self.experts_per_layer {
            return Err(CacheError::Io(format!(
                "expert {} vượt {}",
                key.expert, self.experts_per_layer
            )));
        }
        let expert = key.expert as usize;
        let mut at = 0;
        for (base, slice) in &slices.parts {
            let offset = base
                .checked_add(expert as u64 * *slice as u64)
                .ok_or(CacheError::Overflow)?;
            reader.read_at(offset, &mut dst[at..at + slice])?;
            at += slice;
        }
        Ok(())
    }
}

fn layer_from_tensor_name(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

fn expert_bytes_in_file(index: &GgufIndex) -> u64 {
    index
        .tensors
        .iter()
        .filter(|t| t.class == TensorClass::Expert)
        .try_fold(0u64, |sum, t| sum.checked_add(t.nbytes))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, OutValue, TensorOut, open, write_gguf};
    use crate::plan::plan_file;

    #[test]
    fn catalog_reads_contiguous_expert_slices() {
        let expert = vec![0u8; 800];
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(1)),
            ("llama.expert_count".into(), OutValue::U32(4)),
            ("llama.expert_used_count".into(), OutValue::U32(1)),
        ];
        let tensors = vec![TensorOut {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![200],
            ty: GgmlType::F32,
            data: {
                let mut d = expert.clone();
                for e in 0..4u8 {
                    d[e as usize * 200] = e + 10;
                }
                d
            },
        }];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-session-cat-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = open(&path).unwrap();
        let plan = plan_file(&index, 10_000, 0).unwrap();
        let cat = ExpertCatalog::build(&index, &plan).unwrap();
        assert_eq!(cat.per_expert_bytes, 200);

        struct Mem {
            data: Vec<u8>,
        }
        impl RandomRead for Mem {
            fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), CacheError> {
                dst.copy_from_slice(&self.data[offset as usize..][..dst.len()]);
                Ok(())
            }
        }
        let file = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let mut reader = Mem { data: file };
        let mut buf = vec![0u8; 200];
        cat.read_expert(
            &mut reader,
            ExpertKey {
                layer: 0,
                expert: 2,
            },
            &mut buf,
        )
        .unwrap();
        assert_eq!(buf[0], 12);
    }
}