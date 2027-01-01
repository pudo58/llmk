//! Kiểm tên, cỡ và kiểu số của tensor lúc mở model.

use super::*;

/// q (kèm cổng nếu có), k, v, norm q/k và output của một lớp attention đầy đủ.
pub(super) fn check_attn(index: &GgufIndex, cfg: &ExpConfig, layer: usize) -> Result<(), String> {
    let h = cfg.hidden as u64;
    let p = |rest: &str| format!("blk.{layer}.{rest}");
    expect(
        index,
        &p("attn_q.weight"),
        &[h, cfg.q_rows() as u64],
        Kind::Mat,
    )?;
    expect(
        index,
        &p("attn_k.weight"),
        &[h, cfg.n_kv as u64 * cfg.head_dim as u64],
        Kind::Mat,
    )?;
    expect(
        index,
        &p("attn_v.weight"),
        &[h, cfg.n_kv as u64 * cfg.head_dim as u64],
        Kind::Mat,
    )?;
    if cfg.qk_norm {
        for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
            expect(index, &p(name), &[cfg.head_dim as u64], Kind::F32)?;
        }
    }
    if cfg.qkv_bias {
        let (q, kv) = (cfg.n_q * cfg.head_dim, cfg.n_kv * cfg.head_dim);
        for (name, len) in [("q", q), ("k", kv), ("v", kv)] {
            expect(
                index,
                &p(&format!("attn_{name}.bias")),
                &[len as u64],
                Kind::F32,
            )?;
        }
    }
    expect(
        index,
        &p("attn_output.weight"),
        &[cfg.n_q as u64 * cfg.head_dim as u64, h],
        Kind::Mat,
    )?;
    Ok(())
}

pub(super) enum Kind {
    Mat,
    F32,
    Conv,
}

pub(super) fn expect(
    index: &GgufIndex,
    name: &str,
    dims: &[u64],
    kind: Kind,
) -> Result<(), String> {
    let tensor = index
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| llmk_env::text!("thiếu tensor {name}", "missing tensor {name}"))?;
    if tensor.dims.as_slice() != dims {
        return Err(llmk_env::text!(
            "{name} shape {:?}, cần {dims:?}",
            "{name} shape {:?}, needs {dims:?}",
            tensor.dims
        ));
    }
    match kind {
        Kind::F32 if tensor.ty != GgmlType::F32 => {
            return Err(llmk_env::text!("{name} cần f32", "{name} needs f32"));
        }
        Kind::Conv if tensor.ty != GgmlType::F32 && tensor.ty != GgmlType::F16 => {
            return Err(llmk_env::text!(
                "{name} cần f32 hoặc f16",
                "{name} needs f32 or f16"
            ));
        }
        Kind::Mat if ggml_gemv_dtype(tensor.ty).is_none() => {
            return Err(llmk_env::text!(
                "{name} dtype {:?} chưa có GEMV",
                "{name} dtype {:?} has no GEMV yet",
                tensor.ty
            ));
        }
        _ => {}
    }
    Ok(())
}
