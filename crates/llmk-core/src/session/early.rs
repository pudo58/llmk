//! Đọc expert lớn trên các luồng giữ sẵn: expert đang có người đợi trước, rồi tới các expert đoán là sắp dùng.
//!
//! Đoán sai chỉ tốn một lần đọc: expert đọc sớm nằm ở vùng riêng, không ai lấy thì bị lần đọc sớm sau dùng lại
//! chỗ. Cache RAM chỉ nhận expert đã được dùng thật, nên đoán không đổi thứ tự LRU của nó.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use super::ExpertCatalog;
use super::spread::Aligned;
use crate::cache::{CacheError, ExpertKey, RandomRead};
use crate::io::FileReader;
use llmk_consts::engine::io::{EARLY_BUSY, EARLY_READS};

/// Một ma trận của expert `key` cần đọc.
struct Piece {
    key: ExpertKey,
    offset: u64,
    to: *mut u8,
    len: usize,
    need: usize,
    soon: bool,
}

// SAFETY: `to` trỏ vào buffer của `Entry` cùng khoá. Buffer đó chỉ được trả ra hay bỏ đi khi mọi mảnh của nó đã
// xong hoặc đã rút khỏi hàng đợi, và các mảnh không chồng nhau.
unsafe impl Send for Piece {}

struct Entry {
    /// Không ai đụng tới khi `left` còn khác 0.
    data: Vec<u8>,
    left: usize,
    failed: Option<String>,
    /// Lượt gọi đã xếp nó, để dùng lại chỗ của expert cũ nhất.
    age: u64,
}

#[derive(Default)]
struct Desk {
    now: VecDeque<Piece>,
    soon: VecDeque<Piece>,
    /// Số mảnh đọc sớm đang chạy.
    busy: usize,
    stop: bool,
    entries: HashMap<ExpertKey, Entry>,
}

#[derive(Default)]
struct Shared {
    desk: Mutex<Desk>,
    work: Condvar,
    done: Condvar,
}

impl Shared {
    fn desk(&self) -> MutexGuard<'_, Desk> {
        self.desk.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn run(&self, mut reader: FileReader) {
        let mut desk = self.desk();
        loop {
            if desk.stop {
                return;
            }
            let Some(piece) = desk.next() else {
                desk = self.work.wait(desk).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            drop(desk);
            // SAFETY: xem `Piece`.
            let to = unsafe { std::slice::from_raw_parts_mut(piece.to, piece.len) };
            let read = reader.read_aligned(piece.offset, to, piece.need);
            desk = self.desk();
            desk.busy -= usize::from(piece.soon);
            if let Some(entry) = desk.entries.get_mut(&piece.key) {
                entry.left -= 1;
                if let Err(err) = read {
                    entry.failed.get_or_insert(err.to_string());
                }
                if entry.left == 0 {
                    self.done.notify_all();
                }
            }
            if piece.soon {
                self.work.notify_one();
            }
        }
    }
}

impl Desk {
    fn next(&mut self) -> Option<Piece> {
        if let Some(piece) = self.now.pop_front() {
            return Some(piece);
        }
        if self.busy >= EARLY_BUSY {
            return None;
        }
        let piece = self.soon.pop_front()?;
        self.busy += 1;
        Some(piece)
    }

    fn put(&mut self, key: ExpertKey, mut data: Vec<u8>, jobs: Jobs<'_>, soon: bool, age: u64) {
        let Ok(jobs) = jobs(key, &mut data) else {
            // Khoá lạ: để người đợi nhận lỗi.
            let failed = Some(llmk_env::text!(
                "không có expert {key:?}",
                "no expert {key:?}"
            ));
            let entry = Entry {
                data,
                left: 0,
                failed,
                age,
            };
            self.entries.insert(key, entry);
            return;
        };
        let pieces: Vec<Piece> = jobs
            .into_iter()
            .map(|(offset, to, need)| Piece {
                key,
                offset,
                to: to.as_mut_ptr(),
                len: to.len(),
                need,
                soon,
            })
            .collect();
        let entry = Entry {
            left: pieces.len(),
            data,
            failed: None,
            age,
        };
        self.entries.insert(key, entry);
        if soon {
            self.soon.extend(pieces);
        } else {
            self.now.extend(pieces);
        }
    }

    /// Các mảnh đọc sớm chưa chạy của `key` lên hàng đợi trước.
    fn promote(&mut self, key: ExpertKey) {
        let (mine, rest) = self.soon.drain(..).partition(|piece| piece.key == key);
        self.soon = rest;
        let mine: VecDeque<Piece> = mine;
        self.now.extend(mine.into_iter().map(|mut piece| {
            piece.soon = false;
            piece
        }));
    }

    /// Rút các expert đọc sớm chưa có mảnh nào chạy. Trả buffer của chúng.
    fn cancel(&mut self) -> Vec<Vec<u8>> {
        let mut waiting: HashMap<ExpertKey, usize> = HashMap::new();
        for piece in &self.soon {
            *waiting.entry(piece.key).or_default() += 1;
        }
        waiting.retain(|key, n| {
            self.entries
                .get(key)
                .is_some_and(|entry| entry.left == *n && *n == 3)
        });
        self.soon.retain(|piece| !waiting.contains_key(&piece.key));
        let gone = waiting.keys().filter_map(|key| self.entries.remove(key));
        gone.map(|entry| entry.data).collect()
    }

    /// Buffer của expert đọc sớm cũ nhất đã xong mà không ai lấy, trừ các lượt từ `age` trở đi.
    fn reclaim(&mut self, age: u64) -> Option<Vec<u8>> {
        let idle = self
            .entries
            .iter()
            .filter(|(_, e)| e.left == 0 && e.age < age);
        let (&key, _) = idle.min_by_key(|(key, e)| (e.age, **key))?;
        Some(self.entries.remove(&key)?.data)
    }
}

/// Chỗ đọc của một expert trong buffer của nó (`ExpertCatalog::placed`).
type Jobs<'c> = &'c dyn for<'a> Fn(ExpertKey, &'a mut [u8]) -> Result<Vec<Aligned<'a>>, CacheError>;

pub(crate) struct EarlyReads {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    spare: Vec<Vec<u8>>,
    age: u64,
}

impl EarlyReads {
    /// `spare`: các buffer dành cho đọc sớm.
    pub fn start(reader: &FileReader, spare: Vec<Vec<u8>>) -> std::io::Result<Self> {
        let shared = Arc::new(Shared::default());
        let mut out = Self {
            shared: shared.clone(),
            workers: Vec::new(),
            spare,
            age: 0,
        };
        for _ in 0..EARLY_READS {
            let (reader, shared) = (reader.reopen()?, shared.clone());
            let named = std::thread::Builder::new().name("llmk-expert".into());
            out.workers.push(named.spawn(move || shared.run(reader))?);
        }
        Ok(out)
    }

    /// Xếp các expert `now` rồi `soon`, là các expert không có trong cache. Expert đoán của lần gọi trước mà chưa
    /// bắt đầu đọc thì bỏ. Hết buffer thì thôi: `need` vẫn đọc được expert còn thiếu.
    pub fn fetch(&mut self, catalog: &ExpertCatalog, now: &[ExpertKey], soon: &[ExpertKey]) {
        self.age += 1;
        let (age, len) = (self.age, catalog.slot_bytes());
        let jobs: Jobs<'_> = &|key, to| catalog.placed(key, to);
        let mut desk = self.shared.desk();
        for &key in now {
            if let Some(entry) = desk.entries.get_mut(&key) {
                entry.age = age;
                desk.promote(key);
            }
        }
        self.spare.extend(desk.cancel());
        let all = now.iter().map(|&key| (key, false));
        for (key, soon) in all.chain(soon.iter().map(|&key| (key, true))) {
            if let Some(entry) = desk.entries.get_mut(&key) {
                entry.age = age;
                continue;
            }
            let Some(mut data) = self.spare.pop().or_else(|| desk.reclaim(age)) else {
                break;
            };
            sized(&mut data, len);
            desk.put(key, data, jobs, soon, age);
        }
        drop(desk);
        self.shared.work.notify_all();
    }

    /// Bảo đảm `key` đang được đọc. `data` là buffer cho nó, giữ lại cho lần sau khi nó đã được đọc sớm.
    pub fn need(&mut self, catalog: &ExpertCatalog, key: ExpertKey, mut data: Vec<u8>) {
        let mut desk = self.shared.desk();
        if desk.entries.contains_key(&key) {
            desk.promote(key);
            if data.capacity() > 0 {
                self.spare.push(data);
            }
        } else {
            sized(&mut data, catalog.slot_bytes());
            let jobs: Jobs<'_> = &|key, to| catalog.placed(key, to);
            desk.put(key, data, jobs, false, self.age);
        }
        drop(desk);
        self.shared.work.notify_all();
    }

    /// Chỉ lấy byte khi đọc thành công, giữ lỗi cho người đợi.
    pub fn take(&self, key: ExpertKey) -> Option<Result<Vec<u8>, String>> {
        let mut desk = self.shared.desk();
        if desk.entries.get(&key)?.failed.is_some() {
            return None;
        }
        Self::claim(&mut desk, key)
    }

    /// Như `take` nhưng đợi.
    pub fn wait(&self, key: ExpertKey) -> Result<Vec<u8>, String> {
        let mut desk = self.shared.desk();
        loop {
            if let Some(done) = Self::claim(&mut desk, key) {
                return done;
            }
            desk = self
                .shared
                .done
                .wait(desk)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    fn claim(desk: &mut Desk, key: ExpertKey) -> Option<Result<Vec<u8>, String>> {
        match desk.entries.get(&key) {
            None => Some(Err(llmk_env::text!(
                "expert {key:?} chưa được xếp đọc",
                "expert {key:?} has not been queued for reading"
            ))),
            Some(entry) if entry.left > 0 => None,
            Some(_) => {
                let entry = desk.entries.remove(&key)?;
                Some(entry.failed.map_or(Ok(entry.data), Err))
            }
        }
    }
}

impl Drop for EarlyReads {
    fn drop(&mut self) {
        let mut desk = self.shared.desk();
        desk.stop = true;
        drop(desk);
        self.shared.work.notify_all();
        // Buffer chỉ được trả sau khi mọi luồng thôi ghi vào nó.
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Buffer mới lấy trang nhớ khi được ghi vào, không ghi số 0 trước.
fn sized(data: &mut Vec<u8>, len: usize) {
    if data.capacity() < len {
        *data = vec![0; len];
    }
    data.resize(len, 0);
}
