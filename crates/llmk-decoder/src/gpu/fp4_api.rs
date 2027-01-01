//! Lối vào expert MXFP4 của gpt-oss trên card. Xem `rt/fp4.rs`.

use super::*;

/// Bias gate, up, down của mọi expert một lớp, nối theo ID.
pub(crate) type LayerBias<'a> = [&'a [f32]; 3];

/// Các token dùng một expert: `count` số từ `rows` (u32) và `weights` (f32) trên card.
#[derive(Clone, Copy)]
pub(crate) struct Fp4Use {
    pub rows: u64,
    pub weights: u64,
    pub count: usize,
}

/// Xếp các expert `keys` đang ở trên card cho một token. Trả con trỏ đầu ra (0 khi không có gì) và vị trí
/// trong `keys` của expert card không có. Không đợi.
pub(crate) fn fp4_token(
    keys: &[(ExpertKey, f32)],
    x: u64,
    bias: LayerBias<'_>,
    shape: (usize, usize),
) -> Result<(u64, Vec<usize>), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::fp4_token(keys, x, bias, shape)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (x, bias, shape);
        Ok((0, (0..keys.len()).collect()))
    }
}

/// Có nên chép thêm một expert lên card không. Card còn chỗ thì có; đã đầy thì hỏi `beats` với điểm của expert
/// nguội nhất, và nếu nhận thì expert đó là nạn nhân kế tiếp.
pub(crate) fn fp4_trade(score: impl Fn(ExpertKey) -> f32, beats: impl FnOnce(f32) -> bool) -> bool {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::fp4_trade(score, beats)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (score, beats);
        false
    }
}

/// Chuẩn bị cho các `fp4_lot` của một lớp. `false`: card không giữ được expert nào.
pub(crate) fn fp4_ready(bias: LayerBias<'_>, shape: (usize, usize)) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::fp4_ready(bias, shape)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (bias, shape);
        Ok(false)
    }
}

/// Xếp expert `key` cho các token của `job`: đọc `x`, cộng vào `y`. `false`: expert không ở trên card.
pub(crate) fn fp4_lot(
    key: ExpertKey,
    job: Fp4Use,
    xy: (u64, u64),
    bias: LayerBias<'_>,
    shape: (usize, usize),
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::fp4_lot(key, job, xy, bias, shape)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (key, job, xy, bias, shape);
        Ok(false)
    }
}

/// `y[rows[t]] += ones[t] · (d[t] + bias)` cho `m` hàng; mọi con trỏ ở trên card. Không đợi.
pub(crate) fn rows_add(
    d: (u64, u64),
    to: (u64, u64),
    y: u64,
    shape: (usize, usize),
) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::rows_add(d, to, y, shape)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (d, to, y, shape);
        Err(GemvError::Device(
            llmk_env::tr!("không có card", "no card").into(),
        ))
    }
}
