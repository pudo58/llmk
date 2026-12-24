//! Chỗ trống trên đĩa.

use std::path::Path;

/// Số byte còn ghi được vào thư mục `dir` đang có. `None` khi hệ điều hành không cho biết.
pub fn disk_free(dir: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetDiskFreeSpaceExW(
                dir: *const u16,
                available: *mut u64,
                total: *mut u64,
                free: *mut u64,
            ) -> i32;
        }
        let name: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
        let (mut available, mut total, mut free) = (0, 0, 0);
        // SAFETY: `name` kết thúc bằng 0; ba con trỏ là biến cục bộ còn sống.
        let ok =
            unsafe { GetDiskFreeSpaceExW(name.as_ptr(), &mut available, &mut total, &mut free) };
        (ok != 0).then_some(available)
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStrExt;
        unsafe extern "C" {
            fn statvfs(path: *const std::ffi::c_char, out: *mut u64) -> std::ffi::c_int;
        }
        let name = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
        // `struct statvfs` trên Linux 64-bit: f_bsize, f_frsize, f_blocks, f_bfree, f_bavail, ... tổng 112 byte.
        let mut out = [0u64; 32];
        // SAFETY: `name` kết thúc bằng 0; `out` lớn hơn cấu trúc mà hàm ghi.
        let failed = unsafe { statvfs(name.as_ptr(), out.as_mut_ptr()) };
        (failed == 0).then(|| out[1].saturating_mul(out[4]))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = dir;
        None
    }
}

#[test]
fn a_real_folder_has_room() {
    let here = std::env::temp_dir();
    assert!(disk_free(&here).is_none_or(|bytes| bytes > 0));
    assert_eq!(disk_free(&here.join("không có thư mục này")), None);
}
