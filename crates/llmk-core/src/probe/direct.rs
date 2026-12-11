use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub fn direct_read_bytes_per_sec(dir: &Path, file_bytes: usize) -> io::Result<f64> {
    let nbytes = file_bytes.max(4096).div_ceil(4096) * 4096;
    let path = unique_temp(dir);
    let _remove = RemoveOnDrop(path.clone());
    {
        let mut file = File::create(&path)?;
        let chunk = vec![0xA5u8; 1024 * 1024];
        let mut left = nbytes;
        while left > 0 {
            let n = left.min(chunk.len());
            file.write_all(&chunk[..n])?;
            left -= n;
        }
        file.sync_all()?;
    }
    read_direct_file(&path, nbytes)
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

fn read_direct_file(path: &Path, nbytes: usize) -> io::Result<f64> {
    let file = open_direct(path)?;
    let chunk = 1024 * 1024;
    let mut backing = vec![0u8; chunk + 4096];
    let start = Instant::now();
    let mut acc = 0u64;
    let mut done = 0u64;
    loop {
        let mut offset = 0usize;
        while offset < nbytes {
            let len = (nbytes - offset).min(chunk);
            let buf = aligned_mut(&mut backing, 4096, len);
            let n = read_some(&file, offset as u64, buf)?;
            if n != len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "đọc thẳng thiếu byte",
                ));
            }
            acc = acc
                .wrapping_add(buf[0] as u64)
                .wrapping_add(buf[len - 1] as u64);
            offset += len;
            done += len as u64;
        }
        if start.elapsed() >= Duration::from_millis(200) {
            break;
        }
    }
    std::hint::black_box(acc);
    let seconds = start.elapsed().as_secs_f64().max(1e-9);
    Ok(done as f64 / seconds)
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

#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .read(true)
        .custom_flags(0x4000)
        .open(path)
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
        "đọc thẳng chỉ có trên Linux và Windows",
    ))
}
