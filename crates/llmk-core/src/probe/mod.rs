//! Đo SIMD, RAM và đọc thẳng đĩa trên máy đang chạy.

mod bandwidth;
mod cpu;
mod direct;
mod memory;

pub use bandwidth::ram_read_bytes_per_sec;
pub use cpu::{CpuFeatures, cpu_features};
pub use direct::direct_read_bytes_per_sec;
pub use memory::{MemoryStatus, memory_status};

#[derive(Debug)]
pub struct ProbeReport {
    pub features: CpuFeatures,
    pub memory: MemoryStatus,
    pub ram_read_bytes_per_sec: f64,
    pub direct_read: Result<f64, String>,
}

pub fn probe_report() -> std::io::Result<ProbeReport> {
    let memory = memory_status()?;
    let direct_read = direct_read_bytes_per_sec(&std::env::temp_dir(), 8 * 1024 * 1024)
        .map_err(|err| err.to_string());
    Ok(ProbeReport {
        features: cpu_features(),
        memory,
        ram_read_bytes_per_sec: ram_read_bytes_per_sec(64 * 1024 * 1024),
        direct_read,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_and_a_small_read_do_not_panic() {
        let _ = cpu_features();
        let rate = ram_read_bytes_per_sec(64 * 1024);
        assert!(rate > 0.0);
        let memory = memory_status().unwrap();
        assert!(memory.rss_bytes > 0);
    }
}
