use llmk_core::{GgmlType, ResidentId, Session};
use llmk_cpu::GemvDType;

use super::ExpError;
use crate::moe::ggml_gemv_dtype;

/// Chỉ dùng định danh với Session đã nạp ma trận.
#[derive(Clone, Copy)]
pub struct Matrix {
    id: ResidentId,
    pub ty: GemvDType,
    rows: usize,
    cols: usize,
}

impl Matrix {
    pub fn load(session: &Session, name: &str) -> Result<Self, ExpError> {
        let (ty, rows, cols) = mat_shape(session, name)?;
        Ok(Self {
            id: session.resident_id(name)?,
            ty,
            rows,
            cols,
        })
    }

    pub fn bytes(self, session: &Session) -> &[u8] {
        session.resident(self.id)
    }

    fn check(self, x: &[f32], y: &[f32]) -> Result<(), ExpError> {
        if x.len() != self.cols || y.len() != self.rows {
            return Err(ExpError::Layout(llmk_env::text!(
                "GEMV {}×{} nhận x={}, y={}",
                "GEMV {}×{} got x={}, y={}",
                self.rows,
                self.cols,
                x.len(),
                y.len()
            )));
        }
        Ok(())
    }

    pub fn gemv(self, session: &Session, x: &[f32], y: &mut [f32]) -> Result<(), ExpError> {
        self.check(x, y)?;
        crate::gpu::gemv_or_cpu(self.ty, self.bytes(session), self.rows, self.cols, x, y)?;
        Ok(())
    }
}

pub fn gemv_many<const N: usize>(
    session: &Session,
    matrices: &[Matrix; N],
    x: &[f32],
    ys: &mut [&mut [f32]; N],
) -> Result<(), ExpError> {
    for (m, y) in matrices.iter().zip(ys.iter()) {
        m.check(x, y)?;
    }
    let weights = matrices.map(|m| (m.bytes(session), m.rows));
    if !crate::gpu::try_gemv_many(&weights, x, ys)? {
        for (m, y) in matrices.iter().zip(ys) {
            m.gemv(session, x, y)?;
        }
    }
    Ok(())
}

/// Kind::Conv chấp nhận cả f16 và f32. Chuẩn hóa một lần trước khi ghim.
pub fn f32_named(session: &Session, name: &str) -> Result<Vec<f32>, ExpError> {
    let ty = tensor(session, name)?.ty;
    decode_vector(ty, session.resident_tensor(name)?).ok_or_else(|| {
        ExpError::Layout(llmk_env::text!(
            "{name} không phải vector f16/f32 hợp lệ",
            "{name} is not a valid f16/f32 vector"
        ))
    })
}

fn decode_vector(ty: GgmlType, bytes: &[u8]) -> Option<Vec<f32>> {
    match ty {
        GgmlType::F32 if bytes.len().is_multiple_of(4) => Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        ),
        GgmlType::F16 if bytes.len().is_multiple_of(2) => Some(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| llmk_cpu::f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
        ),
        _ => None,
    }
}

fn tensor<'a>(session: &'a Session, name: &str) -> Result<&'a llmk_core::TensorInfo, ExpError> {
    session
        .index()
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| {
            ExpError::Layout(llmk_env::text!(
                "thiếu tensor {name}",
                "missing tensor {name}"
            ))
        })
}

pub fn dtype_named(session: &Session, name: &str) -> Result<GemvDType, ExpError> {
    let tensor = tensor(session, name)?;
    ggml_gemv_dtype(tensor.ty).ok_or_else(|| {
        ExpError::Layout(llmk_env::text!(
            "{name} chưa có GEMV",
            "{name} has no GEMV yet"
        ))
    })
}

fn mat_shape(session: &Session, name: &str) -> Result<(GemvDType, usize, usize), ExpError> {
    let tensor = tensor(session, name)?;
    let ty = ggml_gemv_dtype(tensor.ty).ok_or_else(|| {
        ExpError::Layout(llmk_env::text!(
            "{name} dtype {:?} chưa có GEMV",
            "{name} dtype {:?} has no GEMV yet",
            tensor.ty
        ))
    })?;
    let cols = usize::try_from(tensor.dims[0])
        .map_err(|_| ExpError::Layout(llmk_env::text!("{name} cột", "{name} columns")))?;
    let rows = if tensor.dims.len() == 1 {
        1
    } else {
        usize::try_from(tensor.dims[1])
            .map_err(|_| ExpError::Layout(llmk_env::text!("{name} hàng", "{name} rows")))?
    };
    Ok((ty, rows, cols))
}

#[cfg(test)]
mod tests {
    use super::{GgmlType, decode_vector};
    #[test]
    fn convolution_uses_declared_precision() {
        assert_eq!(
            decode_vector(GgmlType::F16, &[0, 60, 0, 192]).unwrap(),
            [1., -2.]
        );
        assert_eq!(
            decode_vector(GgmlType::F32, &1f32.to_le_bytes()).unwrap(),
            [1.]
        );
        assert!(decode_vector(GgmlType::F32, &[0, 60]).is_none());
        assert!(decode_vector(GgmlType::F16, &[0]).is_none());
        assert!(decode_vector(GgmlType::Q4K, &[0, 0, 0, 0]).is_none());
    }
}
