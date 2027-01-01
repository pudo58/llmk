use std::io;

#[derive(Clone, Copy, Debug)]
pub struct MemoryStatus {
    pub rss_bytes: u64,
    pub available_bytes: u64,
    /// RAM vật lý của máy.
    pub total_bytes: u64,
}

pub fn memory_status() -> io::Result<MemoryStatus> {
    #[cfg(target_os = "linux")]
    {
        linux_memory()
    }
    #[cfg(target_os = "windows")]
    {
        windows_memory()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            llmk_env::tr!(
                "chưa đọc được RAM trên hệ này",
                "reading RAM is not supported on this system yet"
            ),
        ))
    }
}

#[cfg(target_os = "linux")]
fn linux_memory() -> io::Result<MemoryStatus> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let info = std::fs::read_to_string("/proc/meminfo")?;
    let rss_kb = find_kb(&status, "VmRSS:")
        .ok_or_else(|| io::Error::other(llmk_env::tr!("không thấy VmRSS", "VmRSS not found")))?;
    let avail_kb = find_kb(&info, "MemAvailable:")
        .or_else(|| find_kb(&info, "MemFree:"))
        .ok_or_else(|| {
            io::Error::other(llmk_env::tr!(
                "không thấy MemAvailable",
                "MemAvailable not found"
            ))
        })?;
    let total_kb = find_kb(&info, "MemTotal:").ok_or_else(|| {
        io::Error::other(llmk_env::tr!("không thấy MemTotal", "MemTotal not found"))
    })?;
    let mut out = MemoryStatus {
        rss_bytes: rss_kb * 1024,
        available_bytes: avail_kb * 1024,
        total_bytes: total_kb * 1024,
    };
    if let Some((limit, used)) = cgroup_memory() {
        out.total_bytes = out.total_bytes.min(limit);
        out.available_bytes = out.available_bytes.min(limit.saturating_sub(used));
    }
    Ok(out)
}

/// Giới hạn và mức dùng RAM của cgroup chứa tiến trình (container như Docker, RunPod).
/// `/proc/meminfo` trong container báo RAM của cả máy chủ, nên phải chặn theo cgroup.
/// Mức dùng trừ page cache không hoạt động (`inactive_file`), vì kernel thu hồi được nó;
/// nếu không, file model vừa đọc làm RAM trống trông như bằng 0.
/// `None` khi không có giới hạn. Đọc cgroup v2 trước, rồi v1.
#[cfg(target_os = "linux")]
fn cgroup_memory() -> Option<(u64, u64)> {
    let read =
        |path: &str| -> Option<u64> { std::fs::read_to_string(path).ok()?.trim().parse().ok() };
    let stat_kb = |path: &str, key: &str| -> u64 {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        text.lines()
            .find_map(|line| line.strip_prefix(key)?.trim().parse().ok())
            .unwrap_or(0)
    };
    let groups = [
        (
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory.current",
            "/sys/fs/cgroup/memory.stat",
            "inactive_file ",
        ),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            "/sys/fs/cgroup/memory/memory.stat",
            "total_inactive_file ",
        ),
    ];
    for (max, cur, stat, key) in groups {
        // "max" (v2) không parse được: không giới hạn. v1 không giới hạn là số cực lớn.
        if let Some(limit) = read(max).filter(|&v| v < 1 << 60) {
            let used = read(cur).unwrap_or(0).saturating_sub(stat_kb(stat, key));
            return Some((limit, used));
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn find_kb(text: &str, key: &str) -> Option<u64> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let num = rest.split_whitespace().next()?;
            return num.parse().ok();
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn windows_memory() -> io::Result<MemoryStatus> {
    use std::ffi::c_void;
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page: u64,
        avail_page: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page: 0,
        avail_page: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended: 0,
    };
    // SAFETY: hai struct `#[repr(C)]` đúng bố cục Win32, `cb`/`length` đã đặt bằng kích thước
    // struct; con trỏ trỏ tới biến cục bộ sống suốt lời gọi. `GetCurrentProcess` là pseudo-handle.
    let process_ok =
        unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    // SAFETY: như trên.
    let status_ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if process_ok == 0 || status_ok == 0 {
        return Err(io::Error::other(llmk_env::tr!(
            "không đọc được bộ nhớ Windows",
            "cannot read Windows memory information"
        )));
    }
    Ok(MemoryStatus {
        rss_bytes: counters.working_set_size as u64,
        available_bytes: status.avail_phys,
        total_bytes: status.total_phys,
    })
}
