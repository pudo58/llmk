//! Đọc song song nhiều đoạn của file vào các vùng đích rời nhau.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::*;
use llmk_consts::engine::io::{LOAD_READS, LOAD_READS_MAX};

/// Byte của file từ `offset`, cần chép vào `dst`.
pub(crate) struct Piece<'a> {
    pub offset: u64,
    pub dst: &'a mut [u8],
}

impl Piece<'_> {
    fn end(&self) -> u64 {
        self.offset + self.dst.len() as u64
    }
}

impl FileReader {
    /// Đọc các đoạn tăng dần theo offset. Không đệm thì cả nhóm là một lần đọc đĩa, kể cả phần hở
    /// giữa hai đoạn.
    fn read_group(&mut self, pieces: &mut [Piece<'_>]) -> io::Result<()> {
        let (Some(first), Some(last)) = (pieces.first(), pieces.last()) else {
            return Ok(());
        };
        let (start, end) = (first.offset, last.end());
        match self.direct.as_mut() {
            Some(direct) => {
                let window = direct.window(start, (end - start) as usize)?;
                for piece in pieces {
                    let at = (piece.offset - start) as usize;
                    piece.dst.copy_from_slice(&window[at..at + piece.dst.len()]);
                }
                Ok(())
            }
            None => pieces
                .iter_mut()
                .try_for_each(|piece| read_exact_at(&self.file, piece.offset, piece.dst)),
        }
    }
}

/// Gộp đoạn liền nhau thành nhóm tối đa `LOAD_CHUNK` byte. Đoạn dài hơn thì cắt.
fn groups(mut pieces: Vec<Piece<'_>>) -> Vec<Vec<Piece<'_>>> {
    pieces.sort_by_key(|piece| piece.offset);
    let mut out: Vec<Vec<Piece<'_>>> = Vec::new();
    for Piece { mut offset, dst } in pieces {
        for part in dst.chunks_mut(LOAD_CHUNK) {
            let piece = Piece { offset, dst: part };
            offset = piece.end();
            let joins = out.last().is_some_and(|group| {
                let (first, last) = (&group[0], &group[group.len() - 1]);
                last.end() <= piece.offset
                    && piece.offset - last.end() <= PIECE_GAP
                    && piece.end() - first.offset <= LOAD_CHUNK as u64
            });
            match out.last_mut() {
                Some(group) if joins => group.push(piece),
                _ => out.push(vec![piece]),
            }
        }
    }
    out
}

/// `LLMK_LOAD_READ`: số luồng đọc lúc mở model.
pub(crate) fn load_reads() -> usize {
    llmk_env::LOAD_READ
        .parse::<usize>()
        .map_or(LOAD_READS, |n| n.clamp(1, LOAD_READS_MAX))
}

/// Nơi khác theo dõi và dừng một lượt đọc.
#[derive(Default)]
pub(crate) struct ReadWatch {
    /// Bật thì dừng sau nhóm đang đọc và trả lỗi.
    pub stop: AtomicBool,
    /// Số byte đã nằm ở đích, cộng dồn qua các lượt.
    pub done: AtomicU64,
}

/// Đọc mọi đoạn, mỗi reader một luồng, luồng rảnh lấy nhóm kế theo thứ tự trong file.
pub(crate) fn read_pieces(
    readers: &mut [FileReader],
    pieces: Vec<Piece<'_>>,
    watch: &ReadWatch,
) -> Result<(), CacheError> {
    let queue = Mutex::new(groups(pieces).into_iter());
    let failed: Mutex<Option<CacheError>> = Mutex::new(None);
    let fail = |why: String| {
        let mut slot = failed.lock().unwrap_or_else(|e| e.into_inner());
        slot.get_or_insert(CacheError::Io(why));
    };
    let work = |reader: &mut FileReader| {
        loop {
            if watch.stop.load(Ordering::Relaxed) {
                fail("đã huỷ lượt đọc".into());
            }
            if failed.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                return;
            }
            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some(mut group) = next else {
                return;
            };
            match reader.read_group(&mut group) {
                Ok(()) => {
                    let bytes: usize = group.iter().map(|piece| piece.dst.len()).sum();
                    watch.done.fetch_add(bytes as u64, Ordering::Relaxed);
                }
                Err(err) => fail(err.to_string()),
            }
        }
    };
    if let [reader] = readers {
        work(reader);
    } else {
        std::thread::scope(|scope| {
            for reader in readers {
                scope.spawn(|| work(reader));
            }
        });
    }
    match failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_match_the_file_for_any_layout_and_mode() {
        let path = std::env::temp_dir().join(format!("llmk-pieces-{}.bin", std::process::id()));
        let len = 2 * LOAD_CHUNK + 5 * DIRECT_ALIGN + 123;
        let data: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        // Đoạn không theo thứ tự, liền nhau, hở ít, hở nhiều, dài hơn một nhóm, và chạm cuối file.
        let spans = [
            (9000usize, 5000usize),
            (3, 4094),
            (4097, 1),
            (14_000, 77),
            (400_000, LOAD_CHUNK + 9),
            (len - 5, 5),
        ];
        for direct in [false, true] {
            for threads in [1usize, 4] {
                let mut readers: Vec<FileReader> = (0..threads)
                    .map(|_| {
                        let mut reader = FileReader::open(&path).unwrap();
                        if direct {
                            reader.enable_direct(&path).unwrap();
                        }
                        reader
                    })
                    .collect();
                let mut bufs: Vec<Vec<u8>> = spans.iter().map(|s| vec![0u8; s.1]).collect();
                let pieces = spans
                    .iter()
                    .zip(&mut bufs)
                    .map(|(&(at, _), dst)| Piece {
                        offset: at as u64,
                        dst,
                    })
                    .collect();
                let watch = ReadWatch::default();
                read_pieces(&mut readers, pieces, &watch).unwrap();
                let total: usize = spans.iter().map(|s| s.1).sum();
                assert_eq!(watch.done.load(Ordering::Relaxed), total as u64);
                for ((at, n), got) in spans.iter().zip(&bufs) {
                    assert!(got[..] == data[*at..at + n], "offset {at} dài {n}");
                }
                let mut past = [0u8; 8];
                let over = vec![Piece {
                    offset: len as u64 - 4,
                    dst: &mut past,
                }];
                assert!(read_pieces(&mut readers, over, &watch).is_err());
                let mut one = [0u8; 1];
                let halted = vec![Piece {
                    offset: 0,
                    dst: &mut one,
                }];
                watch.stop.store(true, Ordering::Relaxed);
                assert!(read_pieces(&mut readers, halted, &watch).is_err());
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}
