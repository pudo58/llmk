//! Ánh xạ chỉ đọc cả file model vào không gian địa chỉ. Trang đã đọc là trang sạch của file:
//! hệ điều hành lấy lại được ngay khi thiếu RAM, không phải ghi ra pagefile, lần đọc sau nạp lại.

use std::fs::File;
use std::io;
use std::ops::Range;

/// File đang được ánh xạ. File bị cắt ngắn hoặc ổ đĩa mất trong lúc dùng thì lần đọc trang đó làm
/// tiến trình dừng, nên chỉ dùng cho file model mở suốt phiên.
#[derive(Debug)]
pub(crate) struct FileMap {
    ptr: *const u8,
    len: usize,
    /// Giữ handle mở (Windows: không ai xoá hay cắt được file).
    _file: File,
}

// SAFETY: vùng ánh xạ chỉ đọc và sống tới `Drop`; đọc từ nhiều luồng không đua dữ liệu.
unsafe impl Send for FileMap {}
// SAFETY: như trên.
unsafe impl Sync for FileMap {}

impl FileMap {
    pub(crate) fn open(file: File) -> io::Result<Self> {
        let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        if len == 0 {
            return Err(io::Error::other(llmk_env::tr!("file rỗng", "empty file")));
        }
        let ptr = sys::map(&file, len)?;
        Ok(Self {
            ptr,
            len,
            _file: file,
        })
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: `sys::map` trả vùng chỉ đọc dài `len`, còn sống tới `Drop`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Trả các trang của `[start, end)` cho hệ điều hành. Nội dung không đổi: lần đọc sau nạp lại
    /// từ page cache hoặc từ file.
    pub(crate) fn release(&self, start: usize, end: usize) {
        let end = end.min(self.len);
        if start < end {
            sys::release(self.ptr, start, end);
        }
    }
}

impl FileMap {
    /// Nhờ hệ điều hành nạp trước các đoạn vào RAM bằng lần đọc lớn. Chỉ là gợi ý: thất bại thì
    /// trang vẫn được nạp khi chạm tới.
    pub(crate) fn prefetch(&self, mut ranges: Vec<Range<usize>>) {
        ranges.retain(|range| range.start < range.end && range.end <= self.len);
        sys::prefetch(self.ptr, &ranges);
    }
}

impl Drop for FileMap {
    fn drop(&mut self) {
        sys::unmap(self.ptr, self.len);
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::ops::Range;
    use std::os::windows::io::AsRawHandle;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: *mut c_void,
            attributes: *const c_void,
            protect: u32,
            size_high: u32,
            size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            mapping: *mut c_void,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            bytes: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(base: *const c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn VirtualUnlock(address: *const c_void, bytes: usize) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn PrefetchVirtualMemory(
            process: *mut c_void,
            count: usize,
            entries: *const Entry,
            flags: u32,
        ) -> i32;
    }

    /// `WIN32_MEMORY_RANGE_ENTRY`.
    #[repr(C)]
    struct Entry {
        address: *const c_void,
        bytes: usize,
    }

    pub(super) fn prefetch(ptr: *const u8, ranges: &[Range<usize>]) {
        let entries: Vec<Entry> = ranges
            .iter()
            .map(|range| Entry {
                address: ptr.wrapping_add(range.start).cast(),
                bytes: range.len(),
            })
            .collect();
        // SAFETY: mọi đoạn nằm trong vùng ánh xạ; hàm chỉ nạp trang, không đổi nội dung.
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), entries.len(), entries.as_ptr(), 0) };
    }

    pub(super) fn map(file: &File, len: usize) -> io::Result<*const u8> {
        const PAGE_READONLY: u32 = 2;
        const FILE_MAP_READ: u32 = 4;
        // SAFETY: handle file đang mở; tên null là ánh xạ không tên.
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle().cast(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: mapping vừa tạo; ánh xạ `len` byte từ đầu file.
        let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
        let failed = io::Error::last_os_error();
        // SAFETY: vùng ánh xạ tự giữ mapping, handle này không cần nữa.
        unsafe { CloseHandle(mapping) };
        if ptr.is_null() {
            return Err(failed);
        }
        Ok(ptr as *const u8)
    }

    pub(super) fn unmap(ptr: *const u8, _len: usize) {
        // SAFETY: `ptr` do `map` trả và chưa huỷ.
        unsafe { UnmapViewOfFile(ptr.cast()) };
    }

    pub(super) fn release(ptr: *const u8, start: usize, end: usize) {
        // Gọi trên vùng chưa khoá thì hàm báo lỗi `ERROR_NOT_LOCKED` nhưng gỡ các trang khỏi
        // working set, đúng việc cần làm ở đây.
        // SAFETY: `[start, end)` nằm trong vùng ánh xạ của `ptr`.
        unsafe { VirtualUnlock(ptr.add(start).cast(), end - start) };
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::ops::Range;
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        fn mmap(
            address: *mut c_void,
            bytes: usize,
            protect: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, bytes: usize) -> i32;
        fn madvise(address: *mut c_void, bytes: usize, advice: i32) -> i32;
    }

    pub(super) fn map(file: &File, len: usize) -> io::Result<*const u8> {
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        // SAFETY: fd đang mở; nhân chọn địa chỉ.
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(ptr as *const u8)
    }

    pub(super) fn unmap(ptr: *const u8, len: usize) {
        // SAFETY: `ptr`, `len` do `map` tạo và chưa huỷ.
        unsafe { munmap(ptr as *mut c_void, len) };
    }

    pub(super) fn prefetch(ptr: *const u8, ranges: &[Range<usize>]) {
        const MADV_WILLNEED: i32 = 3;
        // Như `release`.
        const PAGE: usize = 64 << 10;
        for range in ranges {
            let start = range.start / PAGE * PAGE;
            // SAFETY: đoạn nằm trong vùng ánh xạ; `MADV_WILLNEED` chỉ nạp trang trước.
            unsafe {
                madvise(
                    ptr.add(start) as *mut c_void,
                    range.end - start,
                    MADV_WILLNEED,
                )
            };
        }
    }

    pub(super) fn release(ptr: *const u8, start: usize, end: usize) {
        const MADV_DONTNEED: i32 = 4;
        // Trang lớn nhất gặp trên các máy đang hỗ trợ; `madvise` cần địa chỉ căn trang.
        const PAGE: usize = 64 << 10;
        let start = start.next_multiple_of(PAGE);
        if start < end {
            // SAFETY: vùng nằm trong ánh xạ chỉ đọc của file, nên bỏ trang không mất dữ liệu.
            unsafe { madvise(ptr.add(start) as *mut c_void, end - start, MADV_DONTNEED) };
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod sys {
    use std::fs::File;
    use std::io;
    use std::ops::Range;

    pub(super) fn prefetch(_ptr: *const u8, _ranges: &[Range<usize>]) {}

    pub(super) fn map(_file: &File, _len: usize) -> io::Result<*const u8> {
        Err(io::Error::other(llmk_env::tr!(
            "chưa hỗ trợ ánh xạ file trên hệ này",
            "file mapping is not supported on this system yet"
        )))
    }

    pub(super) fn unmap(_ptr: *const u8, _len: usize) {}

    pub(super) fn release(_ptr: *const u8, _start: usize, _end: usize) {}
}
