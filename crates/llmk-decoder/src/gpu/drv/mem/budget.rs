//! `LLMK_DETERMINISTIC`: ngân sách VRAM cố định thay cho số byte trống driver báo.
//!
//! Nơi tính một expert (card hay CPU) và kernel lùi khi thiếu VRAM đều do VRAM trống quyết định,
//! mà số đó đổi theo ứng dụng khác. Ở chế độ này `Ledger` tự trả lời "còn bao nhiêu": hai lượt
//! cùng ngân sách, cùng đầu vào đi đúng một chuỗi quyết định. Driver hết VRAM thật khi ngân sách
//! còn chỗ là lỗi, không phải lý do đẩy expert.

use super::*;
use llmk_consts::decoder::gpu::drv::mem::{
    BUDGET_HEADROOM, BUDGET_PAGE, BUDGET_SLACK, BUDGET_STEP,
};

/// Byte driver thật sự lấy cho một lần cấp: vùng từ nửa trang trở lên chiếm nguyên trang 2 MiB.
/// Vùng nhỏ nằm chung trang nên chỉ tính byte của nó.
pub(super) fn paged(bytes: usize) -> usize {
    if bytes >= BUDGET_PAGE / 2 {
        bytes.next_multiple_of(BUDGET_PAGE)
    } else {
        bytes
    }
}

/// Ngân sách mặc định của card `total` byte: chừa `BUDGET_HEADROOM` cho màn hình và ứng dụng
/// khác, làm tròn xuống `BUDGET_STEP`. Chỉ phụ thuộc loại card.
fn auto_budget(total: u64) -> u64 {
    total.saturating_sub(BUDGET_HEADROOM) / BUDGET_STEP * BUDGET_STEP
}

/// Bật ngân sách cố định trên `dev` vừa mở. Card không còn đủ thì trả lỗi kèm mức nên đặt.
pub(in crate::gpu::drv) fn fix_budget(dev: &mut Device) -> Result<(), GpuError> {
    let asked = std::mem::take(&mut dev.mem.limit) as u64;
    let (free, total) = dev.mem_info()?;
    let budget = if asked != 0 {
        asked
    } else {
        auto_budget(total)
    };
    if budget == 0 || free < budget {
        let fit = free.saturating_sub(BUDGET_STEP) / BUDGET_STEP * BUDGET_STEP;
        return Err(GpuError::msg(llmk_env::text!(
            "LLMK_DETERMINISTIC cần {} MiB VRAM, card chỉ còn trống {} MiB. Đóng bớt ứng dụng \
             dùng card, hoặc đặt LLMK_GPU_VRAM_LIMIT={} cho mọi lượt cần so với nhau",
            "LLMK_DETERMINISTIC needs {} MiB of VRAM, but the card has only {} MiB free. Close some apps \
             that use the card, or set LLMK_GPU_VRAM_LIMIT={} for every run you want to compare",
            budget >> 20,
            free >> 20,
            fit >> 20
        )));
    }
    dev.mem.limit = usize::try_from(budget).unwrap_or(usize::MAX);
    dev.mem.fixed = total;
    Ok(())
}

impl Ledger {
    /// Byte một lần cấp `bytes` tính vào hạn mức.
    pub(super) fn charge(&self, bytes: usize) -> usize {
        if self.fixed != 0 { paged(bytes) } else { bytes }
    }

    /// Phần hạn mức chưa dùng. Chỉ có nghĩa khi `limit != 0`.
    pub(in crate::gpu::drv) fn room(&self) -> usize {
        self.limit.saturating_sub(self.charged)
    }

    /// Số byte trống trả lời cho `mem_info` khi ngân sách cố định.
    pub(in crate::gpu::drv) fn free_fixed(&self) -> u64 {
        self.room().saturating_sub(BUDGET_SLACK) as u64
    }

    /// Lỗi của driver khi cấp `bytes`. Ở ngân sách cố định, thiếu VRAM thật mất mã OOM để không
    /// caller nào đẩy expert hay đổi kernel rồi thử lại.
    pub(super) fn alloc_error(&self, err: GpuError, bytes: usize) -> GpuError {
        if self.fixed == 0 || err.code != CUDA_OOM {
            return err;
        }
        GpuError::msg(llmk_env::text!(
            "LLMK_DETERMINISTIC: card hết VRAM thật khi cấp {} MiB dù ngân sách {} MiB còn {} \
             MiB; ứng dụng khác vừa chiếm VRAM. Đặt LLMK_GPU_VRAM_LIMIT thấp hơn",
            "LLMK_DETERMINISTIC: the card ran out of real VRAM allocating {} MiB although the {} MiB budget still has {} \
             MiB; another app just took VRAM. Set LLMK_GPU_VRAM_LIMIT lower",
            bytes >> 20,
            self.limit >> 20,
            self.room() >> 20
        ))
    }
}

#[test]
fn budget_depends_only_on_card_size() {
    const MIB: u64 = 1 << 20;
    // RTX 4060 báo 8.187,5 MiB; sai khác nhỏ giữa các bản driver không đổi ngân sách.
    assert_eq!(auto_budget(8187 * MIB + MIB / 2), 6784 * MIB);
    assert_eq!(auto_budget(8188 * MIB), 6784 * MIB);
    assert_eq!(auto_budget(24 * 1024 * MIB), 23_296 * MIB);
    assert_eq!(auto_budget(1280 * MIB), 0);
}

/// Sổ chỉ nhận địa chỉ gốc còn giữ: vùng đã trả và địa chỉ nằm giữa một khối không có trong đó.
#[test]
fn the_ledger_lists_only_live_bases() {
    let mut ledger = Ledger::default();
    for ptr in [1024, 2048, 4096, 8192] {
        ledger.take(ptr, 512);
    }
    ledger.give(2048);
    assert_eq!(ledger.size_of(1024 + 256), 0);
    let mut bases = ledger.bases();
    bases.sort_unstable();
    assert_eq!(bases, [1024, 4096, 8192]);
}

#[test]
fn fixed_ledger_counts_pages_and_hides_driver_oom() {
    let oom = || GpuError::cuda(CUDA_OOM, "hết");
    let free = Ledger {
        limit: 10 << 20,
        ..Ledger::default()
    };
    assert_eq!(free.charge((1 << 20) + 1), (1 << 20) + 1);
    assert_eq!(free.alloc_error(oom(), 1).code, CUDA_OOM);
    let fixed = Ledger {
        fixed: 8 << 30,
        charged: 4 << 20,
        ..free
    };
    assert_eq!(fixed.charge(4096), 4096);
    assert_eq!(fixed.charge(1 << 20), 2 << 20);
    assert_eq!(fixed.charge((2 << 20) + 1), 4 << 20);
    assert_eq!((fixed.room(), fixed.free_fixed()), (6 << 20, 0));
    assert_eq!(fixed.alloc_error(oom(), 1).code, 0);
    assert_eq!(fixed.alloc_error(GpuError::cuda(1, "khác"), 1).code, 1);
}
