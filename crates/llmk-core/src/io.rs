use std::fs::File;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

use crate::cache::{CacheError, RandomRead};
pub use llmk_consts::engine::io::DIRECT_ALIGN;
use llmk_consts::engine::io::{DIRECT_CHUNK, LOAD_CHUNK, PIECE_GAP};

mod pace;
pub use pace::LoadWatch;
mod pieces;
pub(crate) use pieces::{Piece, load_reads, read_pieces};

/// Đọc theo offset, không phụ thuộc con trỏ hiện tại của file.
///
/// Mặc định đọc qua page cache của hệ điều hành. `enable_direct` mở thêm các handle
/// không đệm (Windows: `FILE_FLAG_NO_BUFFERING`), để expert đọc từ đĩa không nằm thêm một
/// bản trong Standby List và `--ram` là trần RAM thật.
///
/// Đọc song song 3 phần (gate/up/down) bằng 3 handle, hoặc 8 luồng mẩu 256 KiB, đều không
/// nhanh hơn đọc tuần tự một handle trên RTX 4060 + NVMe đo ngày 2026-12-12, nên giữ một handle.
pub struct FileReader {
    file: File,
    direct: Option<DirectFile>,
    path: PathBuf,
    /// M5: reader phụ (mỗi cái một handle) cho đọc song song một lô expert.
    pool: Vec<FileReader>,
}

impl FileReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: File::open(path)?,
            direct: None,
            // Giữ đường dẫn tuyệt đối lúc mở: reader phụ mở lại file sau, khi thư mục làm việc
            // có thể đã đổi.
            path: std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()),
            pool: Vec::new(),
        })
    }

    /// Số luồng đọc song song khi một lô expert trượt RAM (`LLMK_PAR_READ`, mặc định 4;
    /// `1` tắt). Đo trên NVMe MSI M450 với đọc không đệm 2 MiB: 1 luồng 1.87 GB/s,
    /// 2-8 luồng ~2.6 GB/s.
    pub fn par_reads() -> usize {
        use std::sync::OnceLock;
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| {
            llmk_env::PAR_READ
                .parse::<usize>()
                .map_or(4, |n| n.clamp(1, 16))
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// M6: lấy `n` reader phụ ra ngoài (để đọc trong lúc cache vẫn được mượn); trả bằng
    /// `put_workers`.
    pub(crate) fn take_workers(&mut self, n: usize) -> io::Result<Vec<FileReader>> {
        self.workers(n)?;
        Ok(self.pool.drain(..n).collect())
    }

    pub(crate) fn put_workers(&mut self, mut readers: Vec<FileReader>) {
        readers.append(&mut self.pool);
        self.pool = readers;
    }

    /// `n` reader phụ cùng chế độ (đệm / không đệm), mở dần và dùng lại.
    pub(crate) fn workers(&mut self, n: usize) -> io::Result<&mut [FileReader]> {
        while self.pool.len() < n {
            let reader = self.reopen()?;
            self.pool.push(reader);
        }
        Ok(&mut self.pool[..n])
    }

    /// Một reader mới trên cùng file, cùng chế độ đệm.
    pub(crate) fn reopen(&self) -> io::Result<FileReader> {
        let mut reader = self.reopen_buffered()?;
        if self.direct.is_some() {
            reader.enable_direct(&self.path)?;
        }
        Ok(reader)
    }

    /// Một reader mới trên cùng file, luôn đọc qua page cache. Mở lại theo đường dẫn; kích
    /// thước khác reader này thì báo lỗi thay vì đọc nhầm file.
    pub(crate) fn reopen_buffered(&self) -> io::Result<FileReader> {
        let reader = FileReader::open(&self.path)?;
        if reader.file.metadata()?.len() != self.file.metadata()?.len() {
            return Err(io::Error::other(llmk_env::text!(
                "{} đã đổi kích thước sau khi mở",
                "{} changed size after it was opened",
                self.path.display()
            )));
        }
        Ok(reader)
    }

    /// `n` reader riêng để đọc một lần `bytes` byte rồi giữ trong RAM của tiến trình. RAM trống
    /// không chứa nổi thêm một bản trong page cache thì đọc không đệm; chứa được thì đọc qua page
    /// cache, để lần mở sau lấy từ RAM.
    pub(crate) fn open_bulk(&self, n: usize, bytes: u64) -> io::Result<Vec<FileReader>> {
        let roomy =
            crate::probe::memory_status().is_ok_and(|mem| mem.available_bytes / 5 * 2 >= bytes);
        (0..n)
            .map(|_| {
                let mut reader = self.reopen_buffered()?;
                if !roomy {
                    reader.enable_direct(&self.path)?;
                }
                Ok(reader)
            })
            .collect()
    }

    /// Bật đọc không đệm cho các lần đọc sau. `Ok(false)` khi hệ điều hành chưa hỗ trợ.
    pub fn enable_direct(&mut self, path: &Path) -> io::Result<bool> {
        let Some(file) = open_direct(path)? else {
            return Ok(false);
        };
        self.direct = Some(DirectFile {
            file,
            buf: Vec::new(),
        });
        self.pool.clear();
        Ok(true)
    }

    pub fn is_direct(&self) -> bool {
        self.direct.is_some()
    }
}

impl RandomRead for FileReader {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), CacheError> {
        match self.direct.as_mut() {
            Some(direct) => direct.read(offset, dst),
            None => read_exact_at(&self.file, offset, dst),
        }
        .map_err(|err| CacheError::Io(err.to_string()))
    }

    fn read_aligned(&mut self, offset: u64, dst: &mut [u8], need: usize) -> Result<(), CacheError> {
        match &self.direct {
            Some(direct) => fill_window(&direct.file, offset, dst, need),
            None => read_exact_at(&self.file, offset, &mut dst[..need]),
        }
        .map_err(|err| CacheError::Io(err.to_string()))
    }
}

/// Một handle không đệm cùng buffer căn lề dùng lại giữa các lần đọc.
struct DirectFile {
    file: File,
    buf: Vec<u8>,
}

impl DirectFile {
    /// Đọc `dst.len()` byte tại `offset`, mỗi lần tối đa `DIRECT_CHUNK`.
    fn read(&mut self, mut offset: u64, dst: &mut [u8]) -> io::Result<()> {
        for part in dst.chunks_mut(DIRECT_CHUNK) {
            part.copy_from_slice(self.window(offset, part.len())?);
            offset += part.len() as u64;
        }
        Ok(())
    }

    /// `want` byte tại `offset`, nằm trong buffer căn lề tới lần đọc kế: đọc đoạn căn lề
    /// `DIRECT_ALIGN` bao quanh rồi trả đúng phần cần.
    fn window(&mut self, offset: u64, want: usize) -> io::Result<&[u8]> {
        let start = offset - offset % DIRECT_ALIGN as u64;
        let head = (offset - start) as usize;
        let need = head + want;
        let span = need.div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        if self.buf.len() < span + DIRECT_ALIGN {
            self.buf.resize(span + DIRECT_ALIGN, 0);
        }
        let pad = self.buf.as_ptr().align_offset(DIRECT_ALIGN);
        if pad >= DIRECT_ALIGN {
            return Err(io::Error::other(llmk_env::tr!(
                "không căn lề được buffer đọc không đệm",
                "cannot align the buffer for unbuffered reads"
            )));
        }
        fill_window(&self.file, start, &mut self.buf[pad..pad + span], need)?;
        Ok(&self.buf[pad + head..pad + need])
    }
}

/// Đọc không đệm vào `window` (căn lề) tới khi có `need` byte. Đoạn cuối file có thể ngắn hơn cả `window`.
fn fill_window(file: &File, start: u64, window: &mut [u8], need: usize) -> io::Result<()> {
    let mut got = 0;
    while got < need {
        let n = read_some(file, start + got as u64, &mut window[got..])?;
        if n == 0 {
            return Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                llmk_env::tr!("đọc thiếu byte", "short read"),
            ));
        }
        got += n;
        if !got.is_multiple_of(DIRECT_ALIGN) {
            // Lần đọc ngắn không căn lề chỉ xảy ra ở cuối file.
            break;
        }
    }
    if got < need {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            llmk_env::tr!("đọc thiếu byte", "short read"),
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn open_direct(path: &Path) -> io::Result<Option<File>> {
    use std::os::windows::fs::OpenOptionsExt;
    /// `FILE_FLAG_NO_BUFFERING` trong WinBase.h.
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(path)
        .map(Some)
}

#[cfg(not(windows))]
fn open_direct(_path: &Path) -> io::Result<Option<File>> {
    Ok(None)
}

fn read_exact_at(file: &File, mut offset: u64, dst: &mut [u8]) -> io::Result<()> {
    let mut done = 0;
    while done < dst.len() {
        let n = read_some(file, offset, &mut dst[done..])?;
        if n == 0 {
            return Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                llmk_env::tr!("đọc thiếu byte", "short read"),
            ));
        }
        done += n;
        offset += n as u64;
    }
    Ok(())
}

/// Một lần đọc của hệ điều hành, có thể ngắn hơn `dst`.
fn read_some(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    let got = |read: &io::Result<usize>| read.as_ref().map_or(0, |n| *n);
    pace::timed(dst.len(), got, || read_once(file, offset, dst))
}

#[cfg(unix)]
fn read_once(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(dst, offset)
}

#[cfg(windows)]
fn read_once(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(dst, offset)
}

#[cfg(not(any(unix, windows)))]
fn read_once(_file: &File, _offset: u64, _dst: &mut [u8]) -> io::Result<usize> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        llmk_env::tr!(
            "hệ điều hành này chưa có đọc theo offset",
            "reading at an offset is not supported on this operating system yet"
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_reads_match_buffered_at_unaligned_offsets() {
        let path = std::env::temp_dir().join(format!("llmk-direct-{}.bin", std::process::id()));
        let data: Vec<u8> = (0..(3 * DIRECT_ALIGN + 777))
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();
        let mut reader = FileReader::open(&path).unwrap();
        let direct = reader.enable_direct(&path).unwrap();
        assert_eq!(direct, cfg!(windows));
        for (offset, len) in [
            (0usize, 10usize),
            (5, 4096),
            (4095, 2),
            (100, data.len() - 100),
            (data.len() - 3, 3),
        ] {
            let mut got = vec![0u8; len];
            reader.read_at(offset as u64, &mut got).unwrap();
            assert_eq!(got, data[offset..offset + len], "offset {offset} len {len}");
        }
        let mut past = vec![0u8; 8];
        assert!(reader.read_at(data.len() as u64 - 4, &mut past).is_err());
        drop(reader);
        let _ = std::fs::remove_file(&path);
    }
}
