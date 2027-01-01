pub use llmk_consts::engine::probe::direct::EXPERT_BLOCK_BYTES;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug)]
pub struct DiskRates {
    pub sequential: f64,
    pub random: f64,
}

/// Tuần tự và ngẫu nhiên theo khối expert. File nhỏ hơn một khối thì hạ kích thước khối.
pub fn disk_probe(dir: &Path, file_bytes: usize) -> io::Result<DiskRates> {
    let nbytes = file_bytes.max(4096).div_ceil(4096) * 4096;
    let block = expert_block(nbytes);
    let path = unique_temp(dir);
    let _remove = RemoveOnDrop(path.clone());
    write_file(&path, nbytes)?;
    let sequential = read_sequential(&path, nbytes, block)?;
    let random = read_random(&path, nbytes, block)?;
    Ok(DiskRates { sequential, random })
}

/// Đo tốc độ đọc trên phần đầu của file có sẵn, tối đa `max_bytes`, không ghi gì ra đĩa.
pub fn disk_probe_file(path: &Path, max_bytes: usize) -> io::Result<DiskRates> {
    let len = usize::try_from(fs::metadata(path)?.len()).unwrap_or(usize::MAX);
    let nbytes = len.min(max_bytes) & !4095;
    if nbytes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            llmk_env::tr!(
                "file nhỏ hơn 4096 byte, không đo được",
                "file is smaller than 4096 bytes, cannot measure it"
            ),
        ));
    }
    let block = expert_block(nbytes);
    Ok(DiskRates {
        sequential: read_sequential(path, nbytes, block)?,
        random: read_random(path, nbytes, block)?,
    })
}

fn expert_block(nbytes: usize) -> usize {
    let raw = EXPERT_BLOCK_BYTES.min(nbytes).max(4096);
    let aligned = raw & !4095;
    aligned.max(4096).min(nbytes)
}

fn write_file(path: &Path, nbytes: usize) -> io::Result<()> {
    let mut file = File::create(path)?;
    let chunk = vec![0xA5u8; 1024 * 1024];
    let mut left = nbytes;
    while left > 0 {
        let n = left.min(chunk.len());
        file.write_all(&chunk[..n])?;
        left -= n;
    }
    file.sync_all()
}

fn unique_temp(dir: &Path) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    dir.join(format!("llmk-probe-{}-{nanos}.bin", std::process::id()))
}

struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn read_sequential(path: &Path, nbytes: usize, block: usize) -> io::Result<f64> {
    let file = open_direct(path)?;
    let mut backing = vec![0u8; block + 4096];
    warmup_read(&file, 0, &mut backing, block)?;
    let start = Instant::now();
    let mut acc = 0u64;
    let mut done = 0u64;
    loop {
        let mut offset = 0usize;
        while offset < nbytes {
            let len = (nbytes - offset).min(block);
            let buf = aligned_mut(&mut backing, 4096, len);
            let n = read_some(&file, offset as u64, buf)?;
            if n != len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    llmk_env::tr!("đọc thẳng thiếu byte", "short direct read"),
                ));
            }
            acc = acc.wrapping_add(buf[0] as u64);
            offset += len;
            done += len as u64;
        }
        if start.elapsed() >= Duration::from_millis(200) {
            break;
        }
    }
    std::hint::black_box(acc);
    Ok(done as f64 / start.elapsed().as_secs_f64().max(1e-9))
}

fn read_random(path: &Path, nbytes: usize, block: usize) -> io::Result<f64> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(threads);
        for id in 0..threads {
            let path = path.to_path_buf();
            joins.push(scope.spawn(move || random_worker(&path, nbytes, block, id as u64 + 1)));
        }
        let mut sum = 0.0;
        for join in joins {
            let rate = join.join().map_err(|_| {
                io::Error::other(llmk_env::tr!(
                    "luồng đo SSD",
                    "SSD measurement thread panicked"
                ))
            })??;
            sum += rate;
        }
        Ok(sum)
    })
}

fn random_worker(path: &Path, nbytes: usize, block: usize, seed: u64) -> io::Result<f64> {
    let file = open_direct(path)?;
    let mut backing = vec![0u8; block + 4096];
    warmup_read(&file, 0, &mut backing, block)?;
    let steps = ((nbytes - block) / 4096) + 1;
    let mut state = seed | 1;
    let start = Instant::now();
    let mut acc = 0u64;
    let mut done = 0u64;
    loop {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let off = ((state as usize) % steps) as u64 * 4096;
        let buf = aligned_mut(&mut backing, 4096, block);
        let n = read_some(&file, off, buf)?;
        if n != block {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                llmk_env::tr!("đọc thẳng thiếu byte", "short direct read"),
            ));
        }
        acc = acc.wrapping_add(buf[0] as u64);
        done += block as u64;
        if start.elapsed() >= Duration::from_millis(200) {
            break;
        }
    }
    std::hint::black_box(acc);
    Ok(done as f64 / start.elapsed().as_secs_f64().max(1e-9))
}

fn warmup_read(file: &File, offset: u64, backing: &mut [u8], len: usize) -> io::Result<()> {
    let buf = aligned_mut(backing, 4096, len);
    let n = read_some(file, offset, buf)?;
    if n != len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            llmk_env::tr!("đọc thẳng thiếu byte", "short direct read"),
        ));
    }
    std::hint::black_box(buf[0]);
    Ok(())
}

fn aligned_mut(buf: &mut [u8], align: usize, len: usize) -> &mut [u8] {
    let addr = buf.as_mut_ptr() as usize;
    let off = (align - (addr % align)) % align;
    &mut buf[off..off + len]
}

#[cfg(unix)]
fn read_some(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(dst, offset)
}

#[cfg(windows)]
fn read_some(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(dst, offset)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn o_direct_flag() -> io::Result<i32> {
    Ok(0x4000)
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
fn o_direct_flag() -> io::Result<i32> {
    Ok(0x10000)
}

#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm"))
))]
fn o_direct_flag() -> io::Result<i32> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        llmk_env::tr!(
            "O_DIRECT chưa có cho kiến trúc này",
            "O_DIRECT is not available for this architecture yet"
        ),
    ))
}

#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let flag = o_direct_flag()?;
    OpenOptions::new().read(true).custom_flags(flag).open(path)
}

#[cfg(target_os = "windows")]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    OpenOptions::new()
        .read(true)
        .custom_flags(0x80 | 0x2000_0000)
        .open(path)
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn open_direct(_path: &Path) -> io::Result<File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        llmk_env::tr!(
            "đọc thẳng chỉ có trên Linux và Windows",
            "direct reads are only available on Linux and Windows"
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_file_rates_are_positive() {
        let rates = disk_probe(&std::env::temp_dir(), 64 * 1024).unwrap();
        assert!(rates.sequential > 0.0);
        assert!(rates.random > 0.0);
    }
}
