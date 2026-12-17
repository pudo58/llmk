//! Bố cục và lựa chọn kernel của HC theo lô (FP16 MMA, FP32 đổi thứ tự cộng).

use super::*;

pub(super) fn hc_down_splits(width: usize, rank: usize) -> usize {
    if width >= 2048 && rank <= 512 && width.is_multiple_of(HC_DOWN_SPLITK * 16) {
        HC_DOWN_SPLITK
    } else {
        1
    }
}

/// Bố cục mở rộng trong `batch_tmp` cho đường thử nghiệm `LLMK_GPU_HC_MMA` (chế độ 1..=5).
/// Trọng số FP16 giải lượng tử một lần cho cả lô; `x16` (và `x16_lo`, `part` khi tách hi+lo /
/// split-K) dùng lại cho từng khối `HC_BATCH_TILE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HcMmaLayout {
    pub(super) mode: u8,
    pub(super) down_splits: usize,
    pub(super) off_w_up: usize,
    pub(super) off_w_up_lo: usize,
    pub(super) off_w_down: usize,
    pub(super) off_w_down_lo: usize,
    pub(super) off_x16: usize,
    pub(super) off_x16_lo: usize,
    pub(super) off_part: usize,
    pub(super) total: usize,
}

pub(super) fn hc_mma_layout(
    mode: u8,
    base_total: usize,
    chunk: usize,
    (hc, width, rank): (usize, usize, usize),
    (down_kind, up_kind): (DevKind, DevKind),
) -> Option<HcMmaLayout> {
    if mode == 0 || mode > 5 {
        return None;
    }
    let has_down = matches!(mode, 2 | 4 | 5);
    let split_x = mode >= 3;
    let split_w = mode == 5;
    // `mma_proj` / `mma_proj_acc` / `mma_proj_splitk`: M <= 32768, K chia hết 256, N chia hết 64.
    // `dequant` / `dequant_split`: số phần tử chia hết 256 và số khối vừa u32.
    if chunk == 0
        || chunk > 32768
        || hc == 0
        || width == 0
        || rank == 0
        || !rank.is_multiple_of(256)
        || !width.is_multiple_of(64)
        || !matches!(up_kind, DevKind::Q4 | DevKind::Q6)
    {
        return None;
    }
    if has_down
        && (!width.is_multiple_of(256)
            || !rank.is_multiple_of(64)
            || !matches!(down_kind, DevKind::Q4 | DevKind::Q6))
    {
        return None;
    }
    u32::try_from(chunk.checked_mul(rank.max(hc))?).ok()?;
    u32::try_from(chunk.checked_mul(width)?).ok()?;
    let align = |n: usize| n.checked_next_multiple_of(256);
    let up_elems = width.checked_mul(rank)?;
    u32::try_from(up_elems / 256).ok()?;
    let w_up_bytes = align(up_elems.checked_mul(2)?)?;

    let mut cur = align(base_total)?;
    let off_w_up = cur;
    cur = cur.checked_add(w_up_bytes)?;
    let off_w_up_lo = if split_w {
        let off = cur;
        cur = cur.checked_add(w_up_bytes)?;
        off
    } else {
        0
    };

    let (off_w_down, off_w_down_lo) = if has_down {
        let down_elems = rank.checked_mul(width)?;
        u32::try_from(down_elems / 256).ok()?;
        let block_bytes = match down_kind {
            DevKind::Q4 => 144usize,
            DevKind::Q6 => 210usize,
            _ => return None,
        };
        rank.checked_mul(width / 256)?.checked_mul(block_bytes)?;
        let w_down_bytes = align(down_elems.checked_mul(2)?)?;
        let off_hi = cur;
        cur = cur.checked_add(w_down_bytes)?;
        let off_lo = if split_w {
            let off = cur;
            cur = cur.checked_add(w_down_bytes)?;
            off
        } else {
            0
        };
        (off_hi, off_lo)
    } else {
        (0, 0)
    };

    let pad_m = chunk.checked_next_multiple_of(64)?;
    let x16_k = if has_down { width.max(rank) } else { rank };
    u32::try_from(pad_m.checked_mul(x16_k)?).ok()?;
    let x16_bytes = align(pad_m.checked_mul(x16_k)?.checked_mul(2)?)?;
    let off_x16 = cur;
    cur = cur.checked_add(x16_bytes)?;
    let off_x16_lo = if split_x {
        let off = cur;
        cur = cur.checked_add(x16_bytes)?;
        off
    } else {
        0
    };

    // Giữ chế độ 2 nguyên trạng; split-K chỉ bật cho chế độ tách hi+lo mới (4 và 5).
    let down_splits = if has_down && split_x {
        hc_down_splits(width, rank)
    } else {
        1
    };
    let off_part = if down_splits > 1 {
        let part_bytes = align(
            down_splits
                .checked_mul(chunk)?
                .checked_mul(rank)?
                .checked_mul(4)?,
        )?;
        let off = cur;
        cur = cur.checked_add(part_bytes)?;
        off
    } else {
        0
    };

    Some(HcMmaLayout {
        mode,
        down_splits,
        off_w_up,
        off_w_up_lo,
        off_w_down,
        off_w_down_lo,
        off_x16,
        off_x16_lo,
        off_part,
        total: cur,
    })
}

/// Đường thực thi thay thế cho `LLMK_GPU_HC_MMA` (1..=5 FP16 MMA; 6..=8 đối chứng FP32 chỉ đổi
/// thứ tự cộng).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HcAlt {
    Mma(HcMmaLayout),
    Fp32Reord { down_cap: Option<u32> },
}

pub(super) fn hc_fp32_reord_ok(
    mode: u8,
    (width, rank): (usize, usize),
    (down_kind, up_kind): (DevKind, DevKind),
) -> Option<HcAlt> {
    if !matches!(mode, 6..=8) {
        return None;
    }
    let down = mode != 7;
    if rank == 0 || !rank.is_multiple_of(256) || !matches!(up_kind, DevKind::Q4 | DevKind::Q6) {
        return None;
    }
    if down
        && (width == 0
            || !width.is_multiple_of(256)
            || !matches!(down_kind, DevKind::Q4 | DevKind::Q6))
    {
        return None;
    }
    Some(HcAlt::Fp32Reord {
        down_cap: down.then_some(if mode == 8 { 4 } else { 8 }),
    })
}

pub(crate) struct HcLaunch<'a> {
    pub residual: &'a [f32],
    pub norm: &'a [f32],
    /// Bản ghim của `norm` trên card; 0 thì chép `norm` lên mỗi lần gọi.
    pub norm_dev: u64,
    pub down: DevMat,
    pub up: DevMat,
    pub hc: usize,
    pub hidden: usize,
    pub rank: usize,
    pub with_inject: bool,
    pub eps: f32,
    pub mixed: &'a mut [f32],
    pub inject: &'a mut [f32],
}
