//! Chọn expert trên CPU cho một hàng logit router, theo luật model khai báo (`RouterSpec`), và
//! đóng gói kết quả vào khối 25 từ mà mọi chỗ đọc (`Routed`) dùng chung.

use super::*;

/// Hàm biến logit router thành điểm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterScore {
    Softmax,
    // Chưa bộ đọc nào khai báo; chỉ bật khi model có bằng chứng cho luật này.
    #[allow(dead_code)]
    Sigmoid,
}

/// Luật router của model: hàm điểm và có chuẩn hoá lại khối lượng top-k hay không.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouterSpec {
    pub score: RouterScore,
    pub norm_topk: bool,
}

impl RouterSpec {
    /// Luật của Qwen4 và Qwen3.6, cũng là luật kernel router trên card cài sẵn.
    pub const fn softmax_norm() -> Self {
        Self {
            score: RouterScore::Softmax,
            norm_topk: true,
        }
    }
}

/// Biến `logits` (dài E) thành điểm tại chỗ, chọn `picked.len()` expert (điểm cao trước, hoà
/// lấy ID nhỏ), rồi chuẩn hoá điểm đã chọn theo thứ tự chọn nếu luật yêu cầu. Giữ E điểm để
/// tra theo ID.
pub(crate) fn select_row(
    spec: RouterSpec,
    logits: &mut [f32],
    picked: &mut [u32],
) -> Result<(), ExpError> {
    match spec.score {
        RouterScore::Softmax => softmax(logits),
        RouterScore::Sigmoid => logits.iter_mut().for_each(|v| *v = sigmoid(*v)),
    }
    top_k_indices(logits, picked.len(), picked).map_err(|err| ExpError::Layout(err.to_string()))?;
    if spec.norm_topk {
        let mut mass = 0.0f32;
        for &id in picked.iter() {
            mass += logits[id as usize];
        }
        if mass > 0.0 {
            for &id in picked.iter() {
                logits[id as usize] /= mass;
            }
        }
    }
    Ok(())
}

/// Khối kết quả router từ lựa chọn trên CPU: `k` ID và trọng số theo hạng, cờ trúng và số đếm
/// bằng 0 (mọi expert coi như trượt). Đường prefill router CPU (patch 7b) sẽ dùng.
#[allow(dead_code)]
pub(crate) fn pack_route(picked: &[u32], scores: &[f32]) -> [u32; ROUTE_WORDS] {
    assert!((1..=ROUTE_SLOTS).contains(&picked.len()));
    let mut rb = [0u32; ROUTE_WORDS];
    for (j, &id) in picked.iter().enumerate() {
        rb[j] = id;
        rb[ROUTE_SLOTS + j] = scores[id as usize].to_bits();
    }
    rb
}

#[cfg(test)]
mod tests;
