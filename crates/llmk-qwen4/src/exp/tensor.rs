use llmk_core::Session;
use llmk_cpu::GemvDType;

use super::ExpError;
use crate::moe::ggml_gemv_dtype;

pub fn gemv_named(session: &Session, name: &str, x: &[f32], y: &mut [f32]) -> Result<(), ExpError> {
    let (ty, rows, cols) = mat_shape(session, name)?;
    if x.len() != cols || y.len() != rows {
        return Err(ExpError::Layout(format!(
            "{name}: vector {} không khớp {rows}×{cols}",
            x.len()
        )));
    }
    let weight = session.resident_tensor(name)?;
    crate::gpu::gemv_or_cpu(ty, weight, rows, cols, x, y)?;
    Ok(())
}

/// Nhiều GEMV cùng `x`: một lần đợi card khi mọi ma trận resident, nếu không thì từng cái.
pub fn gemv_named_many(
    session: &Session,
    names: &[&str],
    x: &[f32],
    ys: &mut [&mut [f32]],
) -> Result<(), ExpError> {
    if names.len() != ys.len() {
        return Err(ExpError::Layout("gemv_named_many lệch số đầu ra".into()));
    }
    let mut weights = Vec::with_capacity(names.len());
    for (name, y) in names.iter().zip(ys.iter()) {
        let (_, rows, cols) = mat_shape(session, name)?;
        if x.len() != cols || y.len() != rows {
            return Err(ExpError::Layout(format!(
                "{name}: vector {} không khớp {rows}×{cols}",
                x.len()
            )));
        }
        weights.push((session.resident_tensor(name)?, rows));
    }
    if crate::gpu::try_gemv_many(&weights, x, ys)? {
        return Ok(());
    }
    for (name, y) in names.iter().zip(ys.iter_mut()) {
        gemv_named(session, name, x, y)?;
    }
    Ok(())
}

pub fn f32_named(session: &Session, name: &str) -> Result<Vec<f32>, ExpError> {
    let bytes = session.resident_tensor(name)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(ExpError::Layout(format!("{name} không phải f32")));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

pub fn dtype_named(session: &Session, name: &str) -> Result<GemvDType, ExpError> {
    let tensor = session
        .index()
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| ExpError::Layout(format!("thiếu tensor {name}")))?;
    ggml_gemv_dtype(tensor.ty).ok_or_else(|| ExpError::Layout(format!("{name} chưa có GEMV")))
}

fn mat_shape(session: &Session, name: &str) -> Result<(GemvDType, usize, usize), ExpError> {
    let tensor = session
        .index()
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| ExpError::Layout(format!("thiếu tensor {name}")))?;
    let ty = ggml_gemv_dtype(tensor.ty)
        .ok_or_else(|| ExpError::Layout(format!("{name} dtype {:?} chưa có GEMV", tensor.ty)))?;
    let cols =
        usize::try_from(tensor.dims[0]).map_err(|_| ExpError::Layout(format!("{name} cột")))?;
    let rows = if tensor.dims.len() == 1 {
        1
    } else {
        usize::try_from(tensor.dims[1]).map_err(|_| ExpError::Layout(format!("{name} hàng")))?
    };
    Ok((ty, rows, cols))
}
