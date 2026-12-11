use std::fs::File;
use std::io::{self, ErrorKind};
use std::path::Path;

use crate::cache::{CacheError, RandomRead};

/// Đọc theo offset, không phụ thuộc con trỏ hiện tại của file.
pub struct FileReader {
    file: File,
}

impl FileReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: File::open(path)?,
        })
    }
}

impl RandomRead for FileReader {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), CacheError> {
        read_exact_at(&self.file, offset, dst).map_err(|err| CacheError::Io(err.to_string()))
    }
}

fn read_exact_at(file: &File, mut offset: u64, dst: &mut [u8]) -> io::Result<()> {
    let mut done = 0;
    while done < dst.len() {
        let n = read_some(file, offset, &mut dst[done..])?;
        if n == 0 {
            return Err(io::Error::new(ErrorKind::UnexpectedEof, "đọc thiếu byte"));
        }
        done += n;
        offset += n as u64;
    }
    Ok(())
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

#[cfg(not(any(unix, windows)))]
fn read_some(_file: &File, _offset: u64, _dst: &mut [u8]) -> io::Result<usize> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "hệ điều hành này chưa có đọc theo offset",
    ))
}
