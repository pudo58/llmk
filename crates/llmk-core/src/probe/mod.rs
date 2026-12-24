//! Đo SIMD, RAM và đọc thẳng đĩa trên máy đang chạy.

mod bandwidth;
mod cpu;
mod direct;
mod memory;
mod rivals;
mod space;

pub use bandwidth::{ram_read_bytes_per_sec, ram_read_mt};
pub use cpu::{CpuFeatures, cpu_features};
pub use direct::{DiskRates, disk_probe, disk_probe_file};
pub use memory::{MemoryStatus, memory_status};
pub use rivals::{VramDemand, VramRivals, process_name};
pub use space::disk_free;

#[derive(Clone, Copy, Debug)]
pub struct ProbeConfig {
    pub ram_bytes: usize,
    pub ssd_file_bytes: usize,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self {
            ram_bytes: 256 * 1024 * 1024,
            ssd_file_bytes: 1024 * 1024 * 1024,
        }
    }
}

#[derive(Debug)]
pub struct ProbeReport {
    pub features: CpuFeatures,
    pub memory: MemoryStatus,
    pub ram_read_1t: f64,
    pub ram_read_mt: f64,
    pub disk: Result<DiskRates, String>,
}

pub fn probe_report() -> std::io::Result<ProbeReport> {
    probe_with(ProbeConfig::default())
}

/// Đo đĩa bằng một file thử trong thư mục tạm.
pub fn probe_with(config: ProbeConfig) -> std::io::Result<ProbeReport> {
    let disk = disk_probe(&std::env::temp_dir(), config.ssd_file_bytes);
    report(config, disk)
}

/// Đo đĩa bằng cách đọc chính file `model`, nên số đo là của ổ sẽ chạy.
pub fn probe_model(config: ProbeConfig, model: &std::path::Path) -> std::io::Result<ProbeReport> {
    report(config, disk_probe_file(model, config.ssd_file_bytes))
}

fn report(config: ProbeConfig, disk: std::io::Result<DiskRates>) -> std::io::Result<ProbeReport> {
    let memory = memory_status()?;
    let disk = disk.map_err(|err| err.to_string());
    Ok(ProbeReport {
        features: cpu_features(),
        memory,
        ram_read_1t: ram_read_bytes_per_sec(config.ram_bytes),
        ram_read_mt: ram_read_mt(config.ram_bytes),
        disk,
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
        let many = ram_read_mt(64 * 1024);
        assert!(many > 0.0);
        let memory = memory_status().unwrap();
        assert!(memory.rss_bytes > 0);
    }
}
