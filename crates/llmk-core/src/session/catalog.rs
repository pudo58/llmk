use std::collections::BTreeMap;

use crate::cache::{CacheError, ExpertKey, LayerSource, RandomRead};
use crate::gguf::{GgufIndex, TensorClass};
use crate::plan::{ExpertUnit, FilePlan, PlanError};

use super::error::SessionError;
use super::spread::{Aligned, place};
use llmk_consts::engine::io::SPREAD_EXTRA;

#[derive(Clone, Debug)]
struct LayerSlices {
    /// (thứ tự gate/up/down, offset file của expert 0, byte mỗi expert).
    parts: Vec<(u8, u64, usize)>,
}

#[derive(Clone, Debug)]
pub struct ExpertCatalog {
    pub per_expert_bytes: usize,
    pub experts_per_layer: u32,
    by_layer: BTreeMap<u32, LayerSlices>,
    /// Expert trong RAM xếp theo `spread.rs`.
    spread: bool,
}

impl ExpertCatalog {
    /// Xếp expert để ổ đĩa ghi thẳng vào chỗ của nó, khi mọi lớp có đúng ba ma trận và cùng cỡ.
    pub(crate) fn spread_out(&mut self) {
        let whole = |layer: &LayerSlices| {
            let bytes: usize = layer.parts.iter().map(|part| part.2).sum();
            layer.parts.len() == 3 && bytes == self.per_expert_bytes
        };
        self.spread = self.by_layer.values().all(whole);
    }

    pub(crate) fn spread(&self) -> bool {
        self.spread
    }

    /// Số byte một expert chiếm trong cache RAM.
    pub(crate) fn slot_bytes(&self) -> usize {
        self.per_expert_bytes + if self.spread { SPREAD_EXTRA } else { 0 }
    }

    /// Các lần đọc của expert `key` vào `dst`, xem `spread::place`.
    pub(crate) fn placed<'a>(
        &self,
        key: ExpertKey,
        dst: &'a mut [u8],
    ) -> Result<Vec<Aligned<'a>>, CacheError> {
        let layer = self.by_layer.get(&key.layer);
        let parts = layer.filter(|_| key.expert < self.experts_per_layer);
        let parts = parts.and_then(|layer| <&[_; 3]>::try_from(&layer.parts[..]).ok());
        let parts = parts.ok_or_else(|| {
            CacheError::Io(llmk_env::text!(
                "không có expert {key:?}",
                "no expert {key:?}"
            ))
        })?;
        let at =
            |&(_, base, len): &(u8, u64, usize)| (base + u64::from(key.expert) * len as u64, len);
        place(dst, parts.each_ref().map(at))
    }

    pub fn build(index: &GgufIndex, plan: &FilePlan) -> Result<Self, SessionError> {
        if plan.unit != ExpertUnit::PerExpert {
            return Err(SessionError::ExpertLayout(
                llmk_env::tr!(
                    "session chỉ hỗ trợ metadata PerExpert (llama.block_count × expert_count)",
                    "session only supports PerExpert metadata (llama.block_count × expert_count)"
                )
                .into(),
            ));
        }
        let experts_per_layer = index
            .spec()
            .experts
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                SessionError::ExpertLayout(
                    llmk_env::tr!("thiếu expert_count", "missing expert_count").into(),
                )
            })?;
        if expert_bytes_in_file(index) == 0 {
            return Err(SessionError::ExpertLayout(
                llmk_env::tr!("file không có tensor expert", "file has no expert tensors").into(),
            ));
        }

        let mut by_layer: BTreeMap<u32, LayerSlices> = BTreeMap::new();
        for tensor in &index.tensors {
            if tensor.class != TensorClass::Expert {
                continue;
            }
            let Some(layer) = layer_from_tensor_name(&tensor.name) else {
                continue;
            };
            if !tensor.nbytes.is_multiple_of(experts_per_layer as u64) {
                return Err(SessionError::ExpertLayout(llmk_env::text!(
                    "tensor {} không chia hết cho {experts_per_layer} expert",
                    "tensor {} does not divide evenly into {experts_per_layer} experts",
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
                .push((expert_role(&tensor.name), base, slice));
        }
        if by_layer.is_empty() {
            return Err(SessionError::ExpertLayout(
                llmk_env::tr!(
                    "không tìm được lớp nào từ tên tensor expert",
                    "no layer found in the expert tensor names"
                )
                .into(),
            ));
        }
        for slices in by_layer.values_mut() {
            slices.parts.sort_by_key(|part| (part.0, part.1));
        }
        let per_expert_bytes = by_layer
            .values()
            .map(|layer| layer.parts.iter().map(|(_, _, len)| *len).sum::<usize>())
            .max()
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                SessionError::ExpertLayout(llmk_env::tr!("expert rỗng", "empty expert").into())
            })?;
        let _ = &plan.decision;
        Ok(Self {
            per_expert_bytes,
            experts_per_layer,
            by_layer,
            spread: false,
        })
    }

    pub fn layer_count(&self) -> usize {
        self.by_layer.len()
    }

    /// Byte mỗi lát tensor expert trên lớp, thứ tự gate, up, down.
    pub fn part_byte_lens(&self, layer: u32) -> Result<Vec<usize>, SessionError> {
        let slices = self.by_layer.get(&layer).ok_or_else(|| {
            SessionError::ExpertLayout(llmk_env::text!(
                "không có expert ở lớp {layer}",
                "no experts in layer {layer}"
            ))
        })?;
        Ok(slices.parts.iter().map(|(_, _, len)| *len).collect())
    }

    pub fn read_expert<R: RandomRead>(
        &self,
        reader: &mut R,
        key: ExpertKey,
        dst: &mut [u8],
    ) -> Result<(), CacheError> {
        if dst.len() != self.slot_bytes() {
            return Err(CacheError::Io(
                llmk_env::tr!(
                    "độ dài buffer expert không khớp",
                    "expert buffer length mismatch"
                )
                .into(),
            ));
        }
        if self.spread {
            for (offset, piece, need) in self.placed(key, dst)? {
                reader.read_aligned(offset, piece, need)?;
            }
            return Ok(());
        }
        let slices = self.by_layer.get(&key.layer).ok_or_else(|| {
            CacheError::Io(llmk_env::text!(
                "không có expert ở lớp {}",
                "no experts in layer {}",
                key.layer
            ))
        })?;
        if key.expert >= self.experts_per_layer {
            return Err(CacheError::Io(llmk_env::text!(
                "expert {} vượt {}",
                "expert {} is out of range ({} per layer)",
                key.expert,
                self.experts_per_layer
            )));
        }
        let expert = key.expert as usize;
        let mut at = 0;
        for (_, base, slice) in &slices.parts {
            let end = at + slice;
            if end > dst.len() {
                return Err(CacheError::Io(
                    llmk_env::tr!("expert vượt buffer", "expert exceeds the buffer").into(),
                ));
            }
            let offset = base
                .checked_add(expert as u64 * *slice as u64)
                .ok_or(CacheError::Overflow)?;
            reader.read_at(offset, &mut dst[at..end])?;
            at = end;
        }
        dst[at..].fill(0);
        Ok(())
    }

    /// Các đoạn của expert `key`, mỗi đoạn tối đa `most` byte: chỗ trong file và phần của `dst` nhận nó.
    pub(crate) fn split<'a>(
        &self,
        key: ExpertKey,
        mut dst: &'a mut [u8],
        most: usize,
    ) -> Result<Vec<(u64, &'a mut [u8])>, CacheError> {
        let slices = self
            .by_layer
            .get(&key.layer)
            .filter(|_| key.expert < self.experts_per_layer)
            .ok_or_else(|| {
                CacheError::Io(llmk_env::text!(
                    "không có expert {key:?}",
                    "no expert {key:?}"
                ))
            })?;
        let mut out = Vec::new();
        for &(_, base, len) in &slices.parts {
            let mut offset = base
                .checked_add(u64::from(key.expert) * len as u64)
                .ok_or(CacheError::Overflow)?;
            let mut left = len;
            while left > 0 {
                let take = left.min(most);
                let (piece, rest) = dst.split_at_mut_checked(take).ok_or_else(|| {
                    CacheError::Io(
                        llmk_env::tr!("expert vượt buffer", "expert exceeds the buffer").into(),
                    )
                })?;
                out.push((offset, piece));
                (dst, left) = (rest, left - take);
                offset += take as u64;
            }
        }
        dst.fill(0);
        Ok(out)
    }

    /// M5: đọc một nhóm expert đã xếp theo (lớp, ID). Expert cùng lớp có ID gần nhau
    /// (cách tối đa `gap`) gộp thành một lần đọc mỗi phần (gate/up/down), tối đa `run` expert;
    /// byte của từng expert giống hệt `read_expert`.
    pub(crate) fn read_sorted<R: RandomRead>(
        &self,
        reader: &mut R,
        items: &mut [&mut (ExpertKey, Vec<u8>)],
        gap: u32,
        run: u32,
    ) -> Result<(), CacheError> {
        let len = self.slot_bytes();
        for item in items.iter_mut() {
            if item.1.len() != len {
                item.1.clear();
                item.1.resize(len, 0);
            }
        }
        if self.spread {
            let mut each = items.iter_mut();
            return each.try_for_each(|item| self.read_expert(reader, item.0, &mut item.1));
        }
        let mut tmp: Vec<u8> = Vec::new();
        let mut i = 0;
        while i < items.len() {
            let layer = items[i].0.layer;
            let e0 = items[i].0.expert;
            let mut j = i + 1;
            while j < items.len()
                && items[j].0.layer == layer
                && items[j].0.expert > items[j - 1].0.expert
                && items[j].0.expert - items[j - 1].0.expert <= gap.max(1)
                && items[j].0.expert - e0 < run.max(1)
            {
                j += 1;
            }
            let e1 = items[j - 1].0.expert;
            if e1 >= self.experts_per_layer {
                return Err(CacheError::Io(llmk_env::text!(
                    "expert {e1} vượt {}",
                    "expert {e1} is out of range ({} per layer)",
                    self.experts_per_layer
                )));
            }
            let slices = self.by_layer.get(&layer).ok_or_else(|| {
                CacheError::Io(llmk_env::text!(
                    "không có expert ở lớp {layer}",
                    "no experts in layer {layer}"
                ))
            })?;
            let span = (e1 - e0 + 1) as usize;
            let mut at = 0;
            for (_, base, slice) in &slices.parts {
                let slice = *slice;
                if at + slice > len {
                    return Err(CacheError::Io(
                        llmk_env::tr!("expert vượt buffer", "expert exceeds the buffer").into(),
                    ));
                }
                let bytes = span.checked_mul(slice).ok_or(CacheError::Overflow)?;
                if tmp.len() < bytes {
                    tmp.resize(bytes, 0);
                }
                let offset = base
                    .checked_add(e0 as u64 * slice as u64)
                    .ok_or(CacheError::Overflow)?;
                reader.read_at(offset, &mut tmp[..bytes])?;
                for item in items[i..j].iter_mut() {
                    let k = (item.0.expert - e0) as usize;
                    item.1[at..at + slice].copy_from_slice(&tmp[k * slice..(k + 1) * slice]);
                }
                at += slice;
            }
            for item in items[i..j].iter_mut() {
                item.1[at..].fill(0);
            }
            i = j;
        }
        Ok(())
    }

    /// Phần expert của mọi lớp, xếp theo chỗ nằm trong file.
    pub(super) fn load_order(&self) -> Vec<LayerSource> {
        let mut order: Vec<LayerSource> = self
            .by_layer
            .iter()
            .map(|(&layer, slices)| LayerSource {
                layer,
                parts: slices.parts.iter().map(|part| (part.1, part.2)).collect(),
            })
            .collect();
        order.sort_by_key(|source| source.parts.first().map_or(0, |part| part.0));
        order
    }
}

fn expert_role(name: &str) -> u8 {
    if name.contains("ffn_gate_exps") {
        0
    } else if name.contains("ffn_up_exps") {
        1
    } else if name.contains("ffn_down_exps") {
        2
    } else {
        3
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
        let path =
            std::env::temp_dir().join(format!("llmk-session-cat-{}.gguf", std::process::id()));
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

    #[test]
    fn catalog_orders_gate_before_down_when_the_file_stores_down_first() {
        let mut down = vec![0u8; 400];
        let mut gate = vec![0u8; 200];
        for e in 0..4u8 {
            down[e as usize * 100] = 20 + e;
            gate[e as usize * 50] = 40 + e;
        }
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(1)),
            ("llama.expert_count".into(), OutValue::U32(4)),
            ("llama.expert_used_count".into(), OutValue::U32(1)),
        ];
        let tensors = vec![
            TensorOut {
                name: "blk.0.ffn_down_exps.weight".into(),
                dims: vec![100],
                ty: GgmlType::F32,
                data: down,
            },
            TensorOut {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![50],
                ty: GgmlType::F32,
                data: gate,
            },
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-session-order-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = open(&path).unwrap();
        let plan = plan_file(&index, 10_000, 0).unwrap();
        let cat = ExpertCatalog::build(&index, &plan).unwrap();
        assert_eq!(cat.part_byte_lens(0).unwrap(), vec![50, 100]);
        assert_eq!(cat.per_expert_bytes, 150);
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
        let mut buf = vec![0u8; 150];
        cat.read_expert(
            &mut reader,
            ExpertKey {
                layer: 0,
                expert: 1,
            },
            &mut buf,
        )
        .unwrap();
        assert_eq!(buf[0], 41);
        assert_eq!(buf[50], 21);
        assert_eq!(buf[149], 0);
    }
}
