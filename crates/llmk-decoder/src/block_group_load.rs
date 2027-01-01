//! Nạp nhóm lớp thu nhỏ từ tensor resident `llmk.bg{N}.*` trong GGUF.

use llmk_core::{GgufIndex, OutValue, Session};

use crate::block_group::BlockGroupParams;
use crate::decoder::DecoderError;
use crate::deltanet::DeltaNetParams;
use crate::qsa::QsaParams;
use llmk_consts::decoder::block_group_load::SUBLAYERS;

#[derive(Clone, Debug)]
pub struct BlockGroupHeap {
    pub hidden: usize,
    pub ngram_layer: usize,
    pub ngram_table_rows: u32,
    pub ngram_row_dim: usize,
    pub ngram_kernel: [f32; 3],
    pub ngram_branch_gates: [f32; 4],
    pub qsa_top_k: usize,
    pub qsa_capacity: usize,
    mix_gates: [[f32; 4]; SUBLAYERS],
    scatter_gates: [[f32; 4]; SUBLAYERS],
    dn_w_z: Vec<f32>,
    dn_w_s: Vec<f32>,
    dn_w_u: Vec<f32>,
    dn_w_o: Vec<f32>,
    norm: Vec<f32>,
}

impl BlockGroupHeap {
    pub fn deltanet_params(&self) -> DeltaNetParams<'_> {
        DeltaNetParams {
            w_z: &self.dn_w_z,
            w_s: &self.dn_w_s,
            w_u: &self.dn_w_u,
            w_o: &self.dn_w_o,
            norm_weight: &self.norm,
            hidden: self.hidden,
        }
    }

    pub fn params_with<'s>(&'s self, deltanet: &'s DeltaNetParams<'s>) -> BlockGroupParams<'s> {
        BlockGroupParams {
            hidden: self.hidden,
            ngram_layer: self.ngram_layer,
            ngram_table_rows: self.ngram_table_rows,
            ngram_row_dim: self.ngram_row_dim,
            ngram_kernel: self.ngram_kernel,
            ngram_branch_gates: self.ngram_branch_gates,
            mix_gates: &self.mix_gates,
            scatter_gates: &self.scatter_gates,
            deltanet,
            qsa: QsaParams {
                top_k: self.qsa_top_k,
                hidden: self.hidden,
            },
            qsa_capacity: self.qsa_capacity,
            moe: None,
        }
    }

    /// Thử `llmk.bg{N}.*`; thiếu tensor thì lỗi (dùng `load_or_fallback`).
    pub fn load(session: &Session, group_index: u32) -> Result<Self, DecoderError> {
        Self::load_with_prefix(session, group_index, &format!("llmk.bg{group_index}."))
    }

    /// Nạp nhóm `group_index` hoặc dùng `fallback` khi không có gói packed riêng.
    pub fn load_or_fallback(
        session: &Session,
        group_index: u32,
        fallback: &Self,
    ) -> Result<Self, DecoderError> {
        let prefix = format!("llmk.bg{group_index}.");
        if session
            .index()
            .tensors
            .iter()
            .any(|t| t.name == format!("{prefix}mix_gates"))
        {
            Self::load_with_prefix(session, group_index, &prefix)
        } else {
            Ok(fallback.clone())
        }
    }

    fn load_with_prefix(
        session: &Session,
        _group_index: u32,
        prefix: &str,
    ) -> Result<Self, DecoderError> {
        let hidden = session
            .index()
            .meta_u64("llmk.block_group.hidden")
            .and_then(|n| usize::try_from(n).ok())
            .filter(|h| *h > 0)
            .ok_or_else(|| {
                DecoderError::Layout(
                    llmk_env::tr!(
                        "thiếu llmk.block_group.hidden trong metadata",
                        "llmk.block_group.hidden is missing from the metadata"
                    )
                    .into(),
                )
            })?;
        let square = hidden * hidden;
        let dn_w_z = load_f32_named(session, &format!("{prefix}dn_w_z"), square)?;
        let dn_w_s = load_f32_named(session, &format!("{prefix}dn_w_s"), square)?;
        let dn_w_u = load_f32_named(session, &format!("{prefix}dn_w_u"), square)?;
        let dn_w_o = load_f32_named(session, &format!("{prefix}dn_w_o"), square)?;
        let mix_gates = load_gates_4x4(session, &format!("{prefix}mix_gates"))?;
        let scatter_gates = load_gates_4x4(session, &format!("{prefix}scatter_gates"))?;
        let norm = optional_f32_named(session, &format!("{prefix}norm"), hidden)
            .unwrap_or_else(|| vec![1.0; hidden]);
        let ngram_layer = meta_usize(session.index(), "llmk.block_group.ngram_layer", 1);
        let ngram_table_rows = session
            .index()
            .meta_u64("llmk.block_group.ngram_table_rows")
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(64);
        let ngram_row_dim = meta_usize(session.index(), "llmk.block_group.ngram_row_dim", hidden);
        let ngram_kernel =
            load_f32_slice3(session, &format!("{prefix}ngram_kernel")).unwrap_or([0.25, 1.0, 0.25]);
        let ngram_branch_gates = load_f32_len(session, &format!("{prefix}ngram_branch_gates"), 4)
            .map(|v| {
                let mut a = [0.0; 4];
                a.copy_from_slice(&v);
                a
            })
            .unwrap_or([0.25; 4]);
        let qsa_top_k = meta_usize(session.index(), "llmk.block_group.qsa_top_k", 2);
        let qsa_capacity = meta_usize(session.index(), "llmk.block_group.qsa_capacity", 8);
        Ok(Self {
            hidden,
            ngram_layer,
            ngram_table_rows,
            ngram_row_dim,
            ngram_kernel,
            ngram_branch_gates,
            qsa_top_k,
            qsa_capacity,
            mix_gates,
            scatter_gates,
            dn_w_z,
            dn_w_s,
            dn_w_u,
            dn_w_o,
            norm,
        })
    }
}

pub fn block_group_enabled(index: &GgufIndex) -> bool {
    index.meta_u64("llmk.block_group.enable") == Some(1)
        || crate::stack_map::has_packed_block_group(index, 0)
        || index
            .meta_u64("llmk.block_group.map_blk")
            .is_some_and(|v| v == 1)
}

pub fn block_group_moe_enabled(index: &GgufIndex) -> bool {
    index
        .meta_u64("llmk.block_group.moe")
        .is_some_and(|v| v == 1)
        || crate::stack_map::model_has_moe_stack(index)
}

fn meta_usize(index: &GgufIndex, key: &str, default: usize) -> usize {
    index
        .meta_u64(key)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(default)
}

fn load_f32_named(session: &Session, name: &str, len: usize) -> Result<Vec<f32>, DecoderError> {
    let v = load_f32_len(session, name, len)?;
    Ok(v)
}

fn optional_f32_named(session: &Session, name: &str, len: usize) -> Option<Vec<f32>> {
    load_f32_len(session, name, len).ok()
}

fn load_f32_len(session: &Session, name: &str, len: usize) -> Result<Vec<f32>, DecoderError> {
    let data = session.resident_tensor(name)?;
    if data.len() != len * 4 {
        return Err(DecoderError::Layout(llmk_env::text!(
            "{name}: cần {} float, có {} byte",
            "{name}: needs {} floats, has {} bytes",
            len,
            data.len()
        )));
    }
    Ok(f32_slice(data))
}

fn load_f32_slice3(session: &Session, name: &str) -> Result<[f32; 3], DecoderError> {
    let v = load_f32_len(session, name, 3)?;
    Ok([v[0], v[1], v[2]])
}

fn load_gates_4x4(session: &Session, name: &str) -> Result<[[f32; 4]; SUBLAYERS], DecoderError> {
    let v = load_f32_len(session, name, 16)?;
    let mut out = [[0.0; 4]; SUBLAYERS];
    for (i, chunk) in v.as_chunks::<4>().0.iter().take(SUBLAYERS).enumerate() {
        out[i].copy_from_slice(chunk);
    }
    Ok(out)
}

fn f32_slice(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

pub fn meta_pairs_block_group(hidden: usize) -> Vec<(String, OutValue)> {
    vec![
        ("llmk.block_group.enable".into(), OutValue::U64(1)),
        (
            "llmk.block_group.hidden".into(),
            OutValue::U64(hidden as u64),
        ),
        ("llmk.block_group.ngram_layer".into(), OutValue::U64(1)),
        (
            "llmk.block_group.ngram_table_rows".into(),
            OutValue::U64(64),
        ),
        (
            "llmk.block_group.ngram_row_dim".into(),
            OutValue::U64(hidden as u64),
        ),
        ("llmk.block_group.qsa_top_k".into(), OutValue::U64(2)),
        ("llmk.block_group.qsa_capacity".into(), OutValue::U64(8)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmk_core::{GgmlType, TensorOut, write_gguf};

    #[test]
    fn loads_resident_block_group_tensors() {
        let h = 4;
        let sq = h * h * 4;
        let mut meta = meta_pairs_block_group(h);
        meta.push(("llama.block_count".into(), OutValue::U32(4)));
        let zero = vec![0u8; sq];
        let mix: Vec<u8> = [0.25f32; 16].iter().flat_map(|f| f.to_le_bytes()).collect();
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 4],
                ty: GgmlType::F32,
                data: vec![0; 64],
            },
            TensorOut {
                name: "output.weight".into(),
                dims: vec![4, 4],
                ty: GgmlType::F32,
                data: vec![0; 64],
            },
            TensorOut {
                name: "llmk.bg0.mix_gates".into(),
                dims: vec![16],
                ty: GgmlType::F32,
                data: mix.clone(),
            },
            TensorOut {
                name: "llmk.bg0.scatter_gates".into(),
                dims: vec![16],
                ty: GgmlType::F32,
                data: mix,
            },
            TensorOut {
                name: "llmk.bg0.dn_w_z".into(),
                dims: vec![(h * h) as u64],
                ty: GgmlType::F32,
                data: zero.clone(),
            },
            TensorOut {
                name: "llmk.bg0.dn_w_s".into(),
                dims: vec![(h * h) as u64],
                ty: GgmlType::F32,
                data: zero.clone(),
            },
            TensorOut {
                name: "llmk.bg0.dn_w_u".into(),
                dims: vec![(h * h) as u64],
                ty: GgmlType::F32,
                data: zero.clone(),
            },
            TensorOut {
                name: "llmk.bg0.dn_w_o".into(),
                dims: vec![(h * h) as u64],
                ty: GgmlType::F32,
                data: zero,
            },
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-bg-load-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let session = Session::open(&path, 256 * 1024, 0).unwrap();
        assert!(block_group_enabled(session.index()));
        let heap = BlockGroupHeap::load(&session, 0).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(heap.hidden, 4);
        let dn = heap.deltanet_params();
        assert_eq!(heap.params_with(&dn).hidden, 4);
    }
}
