//! GGUF toy cho test `llmk run` (embed + LM + block group tùy chọn).

use llmk_core::{GgmlType, TensorOut, write_gguf};

use crate::block_group_load::meta_pairs_block_group;

pub struct ToyGgufSpec {
    pub hidden: usize,
    pub vocab: usize,
    pub with_block_group: bool,
    pub block_count: u32,
    /// Thêm `blk.{0..layers-1}.ffn_*` F32 (MoE toy) cho stack mốc 7.
    pub with_blk_moe: bool,
    pub moe_layers: u32,
}

pub fn write_toy_decode_gguf(path: &std::path::Path, spec: ToyGgufSpec) -> Result<(), std::io::Error> {
    let h = spec.hidden;
    let v = spec.vocab;
    let mut emb = vec![0u8; h * v * 4];
    let mut out_w = vec![0u8; v * h * 4];
    for t in 0..v {
        let one = 1f32.to_le_bytes();
        emb[t * h * 4 + (t % h) * 4..t * h * 4 + (t % h) * 4 + 4].copy_from_slice(&one);
        out_w[t * h * 4 + (t % h) * 4..t * h * 4 + (t % h) * 4 + 4].copy_from_slice(&one);
    }
    let mut tensors = vec![
        TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![h as u64, v as u64],
            ty: GgmlType::F32,
            data: emb,
        },
        TensorOut {
            name: "output.weight".into(),
            dims: vec![v as u64, h as u64],
            ty: GgmlType::F32,
            data: out_w,
        },
    ];
    let mut meta = Vec::new();
    let layers = if spec.block_count > 0 {
        spec.block_count
    } else if spec.with_blk_moe {
        spec.moe_layers.max(1)
    } else {
        0
    };
    if layers > 0 {
        meta.push((
            "llama.block_count".into(),
            llmk_core::OutValue::U32(layers),
        ));
    }
    if spec.with_blk_moe {
        meta.push(("llama.expert_count".into(), llmk_core::OutValue::U32(4)));
        meta.push(("llama.expert_used_count".into(), llmk_core::OutValue::U32(2)));
        meta.push(("llmk.block_group.moe".into(), llmk_core::OutValue::U64(1)));
        append_toy_moe_blk(
            &mut tensors,
            h,
            spec.moe_layers.max(layers).max(1),
        );
    }
    if spec.with_block_group {
        meta.extend(meta_pairs_block_group(h));
        let diag = |scale: f32| -> Vec<u8> {
            let mut m = vec![0u8; h * h * 4];
            for i in 0..h {
                m[i * h * 4 + i * 4..i * h * 4 + i * 4 + 4]
                    .copy_from_slice(&scale.to_le_bytes());
            }
            m
        };
        let mix: Vec<u8> = [0.25f32; 16].iter().flat_map(|f| f.to_le_bytes()).collect();
        tensors.extend([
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
                data: diag(0.15),
            },
            TensorOut {
                name: "llmk.bg0.dn_w_s".into(),
                dims: vec![(h * h) as u64],
                ty: GgmlType::F32,
                data: diag(0.35),
            },
            TensorOut {
                name: "llmk.bg0.dn_w_u".into(),
                dims: vec![(h * h) as u64],
                ty: GgmlType::F32,
                data: diag(0.2),
            },
            TensorOut {
                name: "llmk.bg0.dn_w_o".into(),
                dims: vec![(h * h) as u64],
                ty: GgmlType::F32,
                data: diag(1.0),
            },
        ]);
    }
    let bytes = write_gguf(&meta, &tensors).map_err(std::io::Error::other)?;
    std::fs::write(path, bytes)
}

fn append_toy_moe_blk(tensors: &mut Vec<TensorOut>, hidden: usize, layers: u32) {
    const E: usize = 4;
    const TOP: usize = 2;
    const I: usize = 2;
    let slice = hidden * I * 4;
    let router_one = |e: usize, c: usize| -> f32 {
        if c == 0 {
            match e {
                0 => 0.0,
                1 => 3.0,
                2 => 2.0,
                3 => 1.0,
                _ => 0.0,
            }
        } else {
            0.0
        }
    };
    for layer in 0..layers {
        let prefix = format!("blk.{layer}.");
        let mut router = vec![0u8; E * hidden * 4];
        for e in 0..E {
            for c in 0..hidden {
                let v = router_one(e, c).to_le_bytes();
                let off = (e * hidden + c) * 4;
                router[off..off + 4].copy_from_slice(&v);
            }
        }
        let z = vec![0u8; I * hidden * 4];
        let mut gate_blocks = vec![0u8; E * slice];
        let mut up_blocks = vec![0u8; E * slice];
        let mut down_blocks = vec![0u8; E * slice];
        for e in 0..E {
            let strength = (4.0 + e as f32 + layer as f32 * 0.01).to_le_bytes();
            gate_blocks[e * slice..e * slice + 4].copy_from_slice(&strength);
            up_blocks[e * slice..e * slice + 4].copy_from_slice(&1f32.to_le_bytes());
            down_blocks[e * slice..e * slice + 4].copy_from_slice(&1f32.to_le_bytes());
        }
        tensors.extend([
            TensorOut {
                name: format!("{prefix}ffn_gate_inp.weight"),
                dims: vec![E as u64, hidden as u64],
                ty: GgmlType::F32,
                data: router,
            },
            TensorOut {
                name: format!("{prefix}ffn_gate_shexp.weight"),
                dims: vec![I as u64, hidden as u64],
                ty: GgmlType::F32,
                data: z.clone(),
            },
            TensorOut {
                name: format!("{prefix}ffn_up_shexp.weight"),
                dims: vec![I as u64, hidden as u64],
                ty: GgmlType::F32,
                data: z.clone(),
            },
            TensorOut {
                name: format!("{prefix}ffn_down_shexp.weight"),
                dims: vec![hidden as u64, I as u64],
                ty: GgmlType::F32,
                data: z.clone(),
            },
            TensorOut {
                name: format!("{prefix}ffn_gate_exps.weight"),
                dims: vec![(E * I * hidden) as u64],
                ty: GgmlType::F32,
                data: gate_blocks,
            },
            TensorOut {
                name: format!("{prefix}ffn_up_exps.weight"),
                dims: vec![(E * I * hidden) as u64],
                ty: GgmlType::F32,
                data: up_blocks,
            },
            TensorOut {
                name: format!("{prefix}ffn_down_exps.weight"),
                dims: vec![(E * hidden * I) as u64],
                ty: GgmlType::F32,
                data: down_blocks,
            },
        ]);
        let _ = TOP;
    }
}