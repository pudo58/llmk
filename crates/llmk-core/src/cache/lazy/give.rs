//! Trả RAM của expert cho hệ điều hành khi máy thiếu, và đọc lại từ file khi cần.

use super::*;

impl LazyExperts {
    /// Byte của `expert` đang nằm trong RAM: số byte, 0 khi chưa nạp hoặc đã trả.
    pub(crate) fn held(&self, expert: usize) -> usize {
        if self.ready[expert].load(Ordering::Acquire) {
            self.place(expert).0.len
        } else {
            0
        }
    }

    /// Bỏ byte của `experts` (đều đang nằm trong RAM) rồi trả trang cho hệ điều hành. Ai cần lại thì
    /// `get` đọc từ file như lần nạp đầu. Từ đây việc nền dừng, chỉ còn việc gấp, tới khi `hold(false)`.
    ///
    /// # Safety
    /// Không ai đang mượn byte của các expert này, và không lệnh chép nào của card còn đọc chúng.
    pub(crate) unsafe fn forget(&self, mut experts: Vec<usize>) -> u64 {
        experts.sort_unstable();
        // Giữ khoá tới khi trả trang xong: chưa luồng đọc nào nhận được việc ghi vào vùng này.
        let mut desk = self.desk();
        experts.retain(|&expert| self.ready[expert].swap(false, Ordering::AcqRel));
        if experts.is_empty() {
            return 0;
        }
        desk.hold = true;
        desk.dense = 0..0;
        let mut bytes = 0;
        for &expert in &experts {
            desk.parts_left[expert] = None;
            let layer = expert / self.experts;
            desk.layer_left[layer] += 1;
            desk.next[layer] = 0;
            bytes += self.place(expert).0.len as u64;
        }
        self.left.fetch_add(bytes, Ordering::Relaxed);
        for run in experts.chunk_by(|a, b| a + 1 == *b && a / self.experts == b / self.experts) {
            let (place, start) = self.place(run[0]);
            // SAFETY: đoạn nằm trong khối của lớp; theo hợp đồng của hàm không ai đọc, và khoá đang
            // giữ nên không ai ghi.
            unsafe { discard(place.block.ptr.add(start), run.len() * place.len) };
        }
        bytes
    }

    /// `true`: không đọc trước expert nào, chỉ đọc expert có người đợi. `false`: nạp tiếp cho đủ.
    pub(crate) fn hold(&self, on: bool) {
        self.desk().hold = on;
        self.work.notify_all();
    }

    pub(crate) fn holding(&self) -> bool {
        self.desk().hold
    }
}

/// (địa chỉ, số byte) chỗ của `expert` trong RAM, dù byte đang có hay không.
pub(crate) fn span(all: &LazyExperts, expert: usize) -> (usize, usize) {
    let (place, start) = all.place(expert);
    (place.block.ptr as usize + start, place.len)
}

fn whole_pages(ptr: *mut u8, len: usize, page: usize) -> Option<(usize, usize)> {
    if !page.is_power_of_two() {
        return None;
    }
    let skip = ptr.align_offset(page);
    let bytes = len.checked_sub(skip)? / page * page;
    (bytes > 0).then_some((skip, bytes))
}

#[test]
fn discard_excludes_shared_pages() {
    for page in [4096, 16384, 65536] {
        let at = std::ptr::without_provenance_mut(65536);
        let len = 2_580_480;
        assert_eq!(whole_pages(at, len, page), Some((0, len / page * page)));
        assert_eq!(whole_pages(at.wrapping_add(1), page, page), None);
        assert_eq!(
            whole_pages(at.wrapping_add(1), 2 * page, page),
            Some((page - 1, page))
        );
    }
}

/// Trả các trang nằm trọn trong `[ptr, ptr + len)`. Hệ điều hành từ chối thì RAM vẫn bị giữ, không hỏng gì.
/// Trang nào được ghi lại sau đó thì hệ điều hành giữ như trang thường.
///
/// # Safety
/// Vùng do `Block` cấp, không ai đọc hay ghi trong lúc gọi, và nội dung không cần nữa.
unsafe fn discard(ptr: *mut u8, len: usize) {
    #[cfg(target_os = "linux")]
    let page = {
        unsafe extern "C" {
            fn getpagesize() -> std::ffi::c_int;
        }
        // SAFETY: hàm không nhận đối số.
        unsafe { getpagesize() as usize }
    };
    #[cfg(not(target_os = "linux"))]
    let page = 4096;
    let Some((skip, len)) = whole_pages(ptr, len, page) else {
        return;
    };
    // SAFETY: `skip + len` không vượt vùng.
    let at = unsafe { ptr.add(skip) }.cast::<std::ffi::c_void>();
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        const MEM_RESET: u32 = 0x8_0000;
        const PAGE_READWRITE: u32 = 4;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(at: *mut c_void, bytes: usize, kind: u32, protect: u32) -> *mut c_void;
            fn VirtualUnlock(address: *const c_void, bytes: usize) -> i32;
            fn DiscardVirtualMemory(at: *mut c_void, bytes: usize) -> u32;
        }
        // SAFETY: vùng căn trang, đang được cấp, nội dung bỏ được.
        unsafe {
            if VirtualAlloc(at, len, MEM_RESET, PAGE_READWRITE).is_null() {
                DiscardVirtualMemory(at, len);
            } else {
                // Đánh dấu bỏ nội dung rồi gỡ trang khỏi working set: RAM về máy ngay, nhanh hơn
                // `DiscardVirtualMemory` nhiều khi gọi cho từng cụm expert nhỏ. Vùng không khoá nên lệnh báo
                // lỗi, việc gỡ trang vẫn được làm.
                VirtualUnlock(at, len);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        const DONTNEED: i32 = 4;
        unsafe extern "C" {
            fn madvise(at: *mut std::ffi::c_void, bytes: usize, advice: i32) -> i32;
        }
        // SAFETY: như trên; bộ nhớ ẩn danh nên đọc lại ra toàn 0.
        unsafe { madvise(at, len, DONTNEED) };
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = at;
}
