//! Nạp thư viện driver NVIDIA theo hệ điều hành: `nvcuda.dll`/`nvml.dll` trên Windows,
//! `libcuda.so.1`/`libnvidia-ml.so.1` trên Linux. Thư viện không bao giờ được đóng.

use std::ffi::c_void;

/// Tên thư viện CUDA Driver API trên hệ điều hành đang chạy.
pub(super) fn cuda_lib() -> &'static str {
    if cfg!(windows) {
        "nvcuda.dll"
    } else {
        "libcuda.so.1"
    }
}

fn nvml_lib() -> &'static str {
    if cfg!(windows) {
        "nvml.dll"
    } else {
        "libnvidia-ml.so.1"
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
}

#[cfg(target_os = "linux")]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut c_void;
    fn dlsym(module: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
}

#[cfg(windows)]
fn open(name: &str) -> *mut c_void {
    // LOAD_LIBRARY_SEARCH_SYSTEM32: driver NVIDIA nằm trong System32. Không tìm ở thư mục của
    // exe hay thư mục đang đứng, nên một DLL trùng tên ở đó không được nạp.
    let flags = 0x800;
    let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: tên là UTF-16 kết thúc bằng NUL; tham số thứ hai dành riêng, phải null.
    unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) }
}

#[cfg(target_os = "linux")]
fn open(name: &str) -> *mut c_void {
    // RTLD_NOW: giải hết ký hiệu lúc nạp; không RTLD_GLOBAL.
    let flags = 2;
    let Ok(cname) = std::ffi::CString::new(name) else {
        return std::ptr::null_mut();
    };
    // SAFETY: tên là chuỗi C kết thúc bằng NUL.
    unsafe { dlopen(cname.as_ptr(), flags) }
}

/// Mở thư viện CUDA; null khi máy không có driver NVIDIA.
pub(super) fn open_cuda() -> *mut c_void {
    open(cuda_lib())
}

/// Mở thư viện NVML; null khi không có.
pub(super) fn open_nvml() -> *mut c_void {
    open(nvml_lib())
}

/// Địa chỉ hàm `name` (chuỗi byte kết thúc bằng NUL) trong `lib`; null khi thiếu.
pub(super) fn symbol(lib: *mut c_void, name: &[u8]) -> *mut c_void {
    debug_assert_eq!(name.last(), Some(&0));
    #[cfg(windows)]
    // SAFETY: lib do `open` trả về, khác null; tên kết thúc bằng NUL.
    let ptr = unsafe { GetProcAddress(lib, name.as_ptr().cast()) };
    #[cfg(target_os = "linux")]
    // SAFETY: như trên, dlsym trên handle của dlopen.
    let ptr = unsafe { dlsym(lib, name.as_ptr().cast()) };
    ptr
}
