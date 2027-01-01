//! Nhóm luồng bền đọc hàng bảng gather (PLE, embedding) còn thiếu trong row cache.
//!
//! Mỗi luồng giữ một handle riêng: handle đồng bộ của Windows xếp hàng các lần đọc trên cùng
//! handle. Luồng tạo một lần rồi dùng lại, vì trong tiến trình đã nạp driver CUDA, tạo một luồng
//! tốn cỡ 100 µs (mọi DLL nhận thông báo luồng mới): decode chỉ thiếu khoảng 14 hàng mỗi token,
//! tạo 14 luồng mỗi token tốn ngang đọc tuần tự (đo 14/12/2026, commit `ddd56b2`, docs/D3.md).
//!
//! Luồng luôn đọc qua page cache, kể cả khi cache expert LRU đọc không đệm: đo 14/12/2026,
//! trong tiến trình đã mở phiên, 16 handle không đệm đọc hàng 88 byte ngẫu nhiên chỉ đạt khoảng
//! 105–120 µs mỗi hàng (như một luồng), còn 16 handle có đệm khoảng 11 µs. Hàng nhỏ, nên phần
//! page cache giữ thêm (khoảng 4 KiB mỗi hàng, hệ điều hành thu hồi được) nhỏ so với expert.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

use crate::cache::{CacheError, Hush, RandomRead};
use crate::io::FileReader;

/// Một đoạn liền của lời đọc: chỉ số đoạn, offset các hàng, số byte mỗi hàng.
struct Job {
    turn: u64,
    part: usize,
    positions: Vec<u64>,
    row: usize,
    /// Expert đang nạp nhường ổ đĩa tới khi mọi đoạn đọc xong. Luồng đọc giữ nó, không phải bên gọi:
    /// bên gọi có thể đi đợi expert trước khi lấy hàng.
    hush: Option<Arc<Hush>>,
}

/// (lượt, đoạn, byte).
type Done = (u64, usize, Result<Vec<u8>, CacheError>);

/// Một lượt đọc đã giao cho nhóm.
pub(super) struct Sent {
    turn: u64,
    parts: usize,
    /// Byte mỗi đoạn, trừ đoạn cuối có thể ngắn hơn.
    stride: usize,
}

pub(super) struct RowPool {
    jobs: Vec<Sender<Job>>,
    done: Receiver<Done>,
    threads: Vec<JoinHandle<()>>,
    /// Số lượt đã giao. Lượt bị bỏ giữa chừng để lại kết quả mang số cũ, lượt sau bỏ qua chúng.
    turns: u64,
}

impl RowPool {
    /// Tối đa `n` luồng, mỗi luồng một reader có đệm mở lại từ `reader` (cùng file).
    /// `None` khi không có được ít nhất 2 luồng (mở file hay tạo luồng lỗi): gọi đọc tuần tự.
    pub(super) fn new(reader: &FileReader, n: usize) -> Option<Self> {
        let (done_tx, done) = channel::<Done>();
        let mut pool = Self {
            jobs: Vec::with_capacity(n),
            done,
            threads: Vec::with_capacity(n),
            turns: 0,
        };
        for i in 0..n {
            let Ok(mut file) = reader.reopen_buffered() else {
                break;
            };
            let (tx, rx) = channel::<Job>();
            let done_tx = done_tx.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("llmk-row-{i}"))
                .spawn(move || {
                    for job in rx {
                        let got = catch_unwind(AssertUnwindSafe(|| {
                            let mut out = vec![0u8; job.positions.len() * job.row];
                            for (&pos, dst) in job.positions.iter().zip(out.chunks_mut(job.row)) {
                                file.read_at(pos, dst)?;
                            }
                            Ok(out)
                        }))
                        .unwrap_or_else(|_| {
                            Err(CacheError::Io(
                                llmk_env::tr!("luồng đọc hàng panic", "row reader thread panicked")
                                    .into(),
                            ))
                        });
                        drop(job.hush);
                        if done_tx.send((job.turn, job.part, got)).is_err() {
                            break;
                        }
                    }
                });
            match spawned {
                Ok(handle) => {
                    pool.jobs.push(tx);
                    pool.threads.push(handle);
                }
                Err(_) => break,
            }
        }
        (pool.jobs.len() >= 2).then_some(pool)
    }

    /// Đọc các hàng tại `positions` (offset tăng dần) vào `buf` theo đúng thứ tự, chia thành
    /// tối đa một đoạn liền mỗi luồng. `Err(None)`: nhóm không còn dùng được, chưa đọc gì vào
    /// `buf`; gọi đọc tuần tự.
    pub(super) fn read(
        &mut self,
        positions: &[u64],
        buf: &mut [u8],
    ) -> Result<(), Option<CacheError>> {
        if positions.is_empty() {
            return Ok(());
        }
        let sent = self.send(positions, buf.len() / positions.len(), None)?;
        self.receive(&sent, buf)
    }

    /// Giao lượt đọc rồi trở về ngay. `Err(None)` như `read`.
    pub(super) fn send(
        &mut self,
        positions: &[u64],
        row: usize,
        hush: Option<Hush>,
    ) -> Result<Sent, Option<CacheError>> {
        let hush = hush.map(Arc::new);
        self.turns += 1;
        let turn = self.turns;
        let per = positions.len().div_ceil(self.jobs.len());
        let mut parts = 0;
        for (part, (pos, tx)) in positions.chunks(per).zip(&self.jobs).enumerate() {
            let job = Job {
                turn,
                part,
                positions: pos.to_vec(),
                row,
                hush: hush.clone(),
            };
            if tx.send(job).is_err() {
                return Err(None);
            }
            parts += 1;
        }
        Ok(Sent {
            turn,
            parts,
            stride: per * row,
        })
    }

    /// Đợi đủ các đoạn của `sent`. Mỗi đoạn trả đúng một kết quả, kể cả khi panic.
    /// Lượt đã bị lượt sau thay thì kết quả của nó có thể đã bỏ: báo lỗi thay vì đợi mãi.
    pub(super) fn receive(&self, sent: &Sent, buf: &mut [u8]) -> Result<(), Option<CacheError>> {
        if sent.turn != self.turns {
            return Err(Some(CacheError::Io(
                llmk_env::tr!(
                    "lượt đọc hàng đã bị thay",
                    "row read turn has been replaced"
                )
                .into(),
            )));
        }
        let mut err = None;
        let mut left = sent.parts;
        while left > 0 {
            let (turn, part, got) = self.done.recv().map_err(|_| None)?;
            if turn != sent.turn {
                continue;
            }
            left -= 1;
            match got {
                Ok(data) => {
                    let at = part * sent.stride;
                    buf[at..at + data.len()].copy_from_slice(&data);
                }
                Err(e) => {
                    err.get_or_insert(e);
                }
            }
        }
        err.map_or(Ok(()), |e| Err(Some(e)))
    }
}

impl Drop for RowPool {
    fn drop(&mut self) {
        // Đóng kênh việc: mỗi luồng ra khỏi vòng `for job in rx`, đóng handle của nó.
        self.jobs.clear();
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}
