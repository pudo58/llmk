//! K/V và khoá của chuỗi dài thành các khối byte liền nhau, để ghi ra đĩa và đọc lại thẳng vào chỗ.

use super::*;

/// Kiểu số mà mọi mẫu bit đều hợp lệ và không có byte đệm.
pub(crate) trait Plain: Copy + Default {}
impl Plain for i8 {}
impl Plain for u8 {}
impl Plain for f32 {}

impl<T: Plain, const W: usize> Rows<T, W> {
    fn raw(&self) -> impl Iterator<Item = &[u8]> {
        self.blocks.iter().map(|block| {
            // SAFETY: `T` là số không có byte đệm, và khối sống cùng `self`.
            unsafe {
                std::slice::from_raw_parts(block.as_ptr().cast(), size_of_val(block.as_slice()))
            }
        })
    }

    /// Chỉ dùng cho bản vừa cấp: khối đang dùng chung thì được chép ra.
    fn raw_mut(&mut self) -> impl Iterator<Item = &mut [u8]> {
        self.blocks.iter_mut().map(|block| {
            let block = Arc::make_mut(block).as_mut_slice();
            // SAFETY: mọi mẫu bit đều là `T` hợp lệ; `block` được mượn độc quyền.
            unsafe { std::slice::from_raw_parts_mut(block.as_mut_ptr().cast(), size_of_val(block)) }
        })
    }
}

impl LongState {
    /// Tổng số byte của `raw` cho chuỗi `len` vị trí trên `slots` lớp, tính mà không cấp bộ nhớ.
    pub(crate) fn disk_bytes(len: usize, compress: usize, slots: usize) -> Option<usize> {
        use llmk_consts::decoder::exp::long::{LANE, LANE_BYTES};
        let rows = len.div_ceil(BLOCK).checked_mul(slots)?;
        let lanes = (len.checked_div(compress)?)
            .div_ceil(LANE)
            .div_ceil(BLOCK)
            .checked_mul(slots)?;
        let kv = rows.checked_mul(BLOCK * (KV_ROW + 4 * KV_HEADS))?;
        let index = lanes.checked_mul(BLOCK * (LANE_BYTES + 4 * LANE))?;
        kv.checked_add(index)
    }

    /// Chuỗi `len` vị trí chưa có nội dung. `raw`: xem `LongSlot::raw`, mỗi lớp một phần tử.
    pub(crate) fn blank(len: usize, compress: usize, raw: &[Vec<f32>]) -> Self {
        let slots: Vec<LongSlot> = raw
            .iter()
            .map(|raw| {
                let mut slot = LongSlot {
                    raw: raw.clone(),
                    ..LongSlot::default()
                };
                slot.kv.grow(len);
                slot.scale.grow(len);
                slot.index.grow(len / compress);
                slot
            })
            .collect();
        Self {
            pools: slots.iter().map(|_| Pool::default()).collect(),
            slots,
            era: 0,
        }
    }

    /// Mọi khối nhớ, theo một thứ tự cố định. `raw_mut` của chuỗi cùng cỡ trả đúng các khối tương ứng.
    pub(crate) fn raw(&self) -> Vec<&[u8]> {
        let mut out = Vec::new();
        for slot in &self.slots {
            out.extend(slot.kv.raw());
            out.extend(slot.scale.raw());
            out.extend(slot.index.keys.raw());
            out.extend(slot.index.scale.raw());
        }
        out
    }

    pub(crate) fn raw_mut(&mut self) -> Vec<&mut [u8]> {
        let mut out = Vec::new();
        for slot in &mut self.slots {
            out.extend(slot.kv.raw_mut());
            out.extend(slot.scale.raw_mut());
            out.extend(slot.index.keys.raw_mut());
            out.extend(slot.index.scale.raw_mut());
        }
        out
    }
}

#[test]
fn disk_bytes_match_what_raw_holds() {
    for len in [1, BLOCK, BLOCK + 1, BLOCK * 8 * 4 + 4] {
        for loose in [vec![], vec![0f32; 128]] {
            let long = LongState::blank(len, 4, &[loose.clone(), loose]);
            let held: usize = long.raw().iter().map(|block| block.len()).sum();
            assert_eq!(LongState::disk_bytes(len, 4, 2), Some(held), "{len}");
        }
    }
    assert_eq!(LongState::disk_bytes(usize::MAX, 4, 2), None);
    assert_eq!(LongState::disk_bytes(BLOCK, 0, 2), None);
}
