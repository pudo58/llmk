//! Nạp mọi expert vào RAM trên luồng nền. Ai cần expert nào thì chỉ đợi expert đó
//! (`LazyExperts`), nên model trả lời được trước khi nạp xong.
//!
//! Việc nền đọc không đệm, để page cache không giữ thêm một bản và đẩy ứng dụng khác ra đĩa. Việc gấp
//! là các lần đọc nhỏ rải rác. Windows đồng bộ page cache ở mỗi lần đọc không đệm của file đang ánh
//! xạ, nên đọc nhỏ phải đi qua page cache: 3,5 thay vì 1,7 GB/s trên NVMe MSI M450.

use std::sync::Arc;

use llmk_consts::engine::io::LOAD_NEAR_THREADS;

use super::*;
use crate::cache::{CacheError, LazyExperts, LazySlots, LoadJob, RandomRead};
use crate::io::{Piece, load_reads, read_pieces};

/// Lượt nạp đang chạy. Bỏ nó giữa chừng thì các luồng dừng, và expert chưa nạp báo lỗi khi dùng.
pub struct ExpertLoad {
    all: Arc<LazyExperts>,
    threads: Vec<std::thread::JoinHandle<()>>,
    bytes: u64,
    since: std::time::Instant,
}

impl Drop for ExpertLoad {
    fn drop(&mut self) {
        self.all.stop();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

struct Reader {
    all: Arc<LazyExperts>,
    /// Đọc việc gấp và việc nền.
    near: FileReader,
    far: FileReader,
    far_limit: usize,
}

/// Luồng đọc panic thì người đang đợi expert phải nhận lỗi thay vì đợi mãi.
struct StopOnPanic(Arc<LazyExperts>);

impl Drop for StopOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.stop();
        }
    }
}

impl Reader {
    fn run(mut self) {
        let _guard = StopOnPanic(self.all.clone());
        while let Some(job) = self.all.take(self.far_limit) {
            let read = self.read(&job).map_err(|err| err.to_string());
            self.all.done(&job, read);
        }
    }

    fn read(&mut self, job: &LoadJob) -> Result<(), CacheError> {
        match job {
            LoadJob::Near { expert, part } => {
                // SAFETY: `take` giao phần này cho đúng luồng này; `dst` bị thả trước `done`.
                let (offset, dst) = unsafe { self.all.piece(*expert, *part) };
                self.near.read_at(offset, dst)
            }
            LoadJob::Far(group) => {
                let pieces = group
                    .iter()
                    .flat_map(|&expert| (0..self.all.part_count(expert)).map(move |p| (expert, p)))
                    .map(|(expert, part)| {
                        // SAFETY: như trên, mỗi phần của cụm một lần.
                        let (offset, dst) = unsafe { self.all.piece(expert, part) };
                        Piece { offset, dst }
                    })
                    .collect();
                read_pieces(std::slice::from_mut(&mut self.far), pieces)
            }
        }
    }
}

impl ExpertLoad {
    /// Ở chế độ preload, đưa mọi expert vào cache của `session` rồi đọc byte của chúng trên luồng
    /// nền. `None` khi không có gì để nạp.
    pub fn begin(session: &mut Session) -> Result<Option<Self>, SessionError> {
        if session.plan.file.decision.mode != ExpertMode::Preload {
            return Ok(None);
        }
        let Some(catalog) = &session.catalog else {
            return Ok(None);
        };
        let experts = catalog.experts_per_layer as usize;
        let sources = catalog.load_order();
        let cache = &mut session.expert_cache;
        let total = sources
            .len()
            .checked_mul(experts)
            .ok_or(CacheError::Overflow)?;
        if total > cache.capacity() {
            return Err(CacheError::Io(format!(
                "preload {total} expert nhưng cache chỉ có {} slot",
                cache.capacity()
            ))
            .into());
        }
        let first = sources.first().map(|source| ExpertKey {
            layer: source.layer,
            expert: 0,
        });
        if first.is_none_or(|key| cache.contains(key)) {
            return Ok(None);
        }
        let all = Arc::new(LazyExperts::new(sources, experts)?);
        cache.fill_lazy(&all)?;
        let far_limit = load_reads();
        let threads = far_limit.max(LOAD_NEAR_THREADS);
        let io = |err: std::io::Error| CacheError::Io(err.to_string());
        let mut load = Self {
            bytes: all.left(),
            since: std::time::Instant::now(),
            all,
            threads: Vec::with_capacity(threads),
        };
        let far = cache.reader().open_bulk(threads, load.left()).map_err(io)?;
        for far in far {
            let reader = Reader {
                all: load.all.clone(),
                near: cache.reader().reopen_buffered().map_err(io)?,
                far,
                far_limit,
            };
            let thread = std::thread::Builder::new()
                .name("llmk-nap-expert".into())
                .spawn(move || reader.run())
                .map_err(io)?;
            load.threads.push(thread);
        }
        Ok(Some(load))
    }

    /// Số byte expert chưa vào RAM.
    pub fn left(&self) -> u64 {
        self.all.left()
    }

    /// Tổng số byte của lượt nạp, và số giây từ lúc bắt đầu tới lúc xong (hoặc tới lúc này).
    pub fn progress(&self) -> (u64, f64) {
        let end = self.all.finished().unwrap_or_else(std::time::Instant::now);
        let secs = end.saturating_duration_since(self.since).as_secs_f64();
        (self.bytes, secs)
    }

    pub fn layers(&self) -> usize {
        self.all.layer_count()
    }

    /// Đợi `count` lớp đầu trong file vào RAM đủ.
    pub fn wait_layers(&self, count: usize) -> Result<(), SessionError> {
        Ok(self.all.wait_layers(count)?)
    }
}

impl Session {
    /// Khi planner chọn preload, đọc hết expert vào RAM. Trả số expert đã đọc: lần sau không đọc đĩa
    /// nên là 0, chế độ LRU cũng vậy.
    pub fn preload_routed_experts(&mut self) -> Result<u64, SessionError> {
        let Some(load) = ExpertLoad::begin(self)? else {
            return Ok(0);
        };
        load.wait_layers(load.layers())?;
        Ok(load.layers() as u64 * u64::from(self.catalog()?.experts_per_layer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, OutValue, TensorOut, write_gguf};

    const LAYERS: u32 = 5;
    const EXPERTS: usize = 40;

    /// 5 lớp, 40 expert, ba phần cỡ khác nhau, `down` nằm trước `gate` trong file.
    fn model(name: &str) -> std::path::PathBuf {
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(LAYERS)),
            ("llama.expert_count".into(), OutValue::U32(EXPERTS as u32)),
            ("llama.expert_used_count".into(), OutValue::U32(1)),
        ];
        let mut tensors = Vec::new();
        for layer in 0..LAYERS as usize {
            for (part, (kind, dim)) in [("down", 3000u64), ("gate", 1000), ("up", 2000)]
                .into_iter()
                .enumerate()
            {
                let bytes = dim as usize * 4;
                tensors.push(TensorOut {
                    name: format!("blk.{layer}.ffn_{kind}_exps.weight"),
                    dims: vec![dim],
                    ty: GgmlType::F32,
                    data: (0..bytes)
                        .map(|i| ((i * 7 + layer * 53 + part * 101) % 251) as u8)
                        .collect(),
                });
            }
        }
        let path =
            std::env::temp_dir().join(format!("llmk-nap-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, write_gguf(&meta, &tensors).unwrap()).unwrap();
        path
    }

    fn check(session: &Session, path: &Path, keys: impl Iterator<Item = ExpertKey>) {
        let catalog = session.catalog().unwrap();
        let mut reader = FileReader::open(path).unwrap();
        let mut want = vec![0u8; catalog.per_expert_bytes];
        for key in keys {
            catalog.read_expert(&mut reader, key, &mut want).unwrap();
            assert_eq!(session.expert_cache().peek(key), Some(&want[..]), "{key:?}");
        }
    }

    #[test]
    fn experts_have_the_right_bytes_while_the_load_still_runs() {
        let path = model("byte");
        let mut session = Session::open(&path, 1 << 24, 0).unwrap();
        assert_eq!(session.plan().file.decision.mode, ExpertMode::Preload);
        let load = ExpertLoad::begin(&mut session).unwrap().unwrap();
        // Hỏi từ lớp cuối về, trộn hỏi lẻ, hỏi cả lớp và hỏi cả lô qua `with_experts_stream`.
        let key = |layer, expert| ExpertKey { layer, expert };
        check(&session, &path, [key(4, 39), key(2, 7)].into_iter());
        let batch: Vec<ExpertKey> = (0..EXPERTS as u32).map(|e| key(3, e)).collect();
        session
            .with_experts_stream(&batch, |stream| {
                for &i in stream.order() {
                    assert_eq!(stream.get(i)?.len(), 24_000 / EXPERTS);
                }
                Ok(())
            })
            .unwrap();
        check(&session, &path, batch.into_iter());
        load.wait_layers(load.layers()).unwrap();
        assert_eq!(load.left(), 0);
        assert_eq!(session.preloaded_experts().len(), LAYERS as usize * EXPERTS);
        drop(load);
        check(
            &session,
            &path,
            (0..LAYERS).flat_map(|l| (0..EXPERTS as u32).map(move |e| key(l, e))),
        );
        assert!(ExpertLoad::begin(&mut session).unwrap().is_none());
        drop(session);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dropping_a_load_early_stops_its_threads() {
        let path = model("bo");
        let mut session = Session::open(&path, 1 << 24, 0).unwrap();
        let load = ExpertLoad::begin(&mut session).unwrap().unwrap();
        drop(load);
        drop(session);
        // Windows chỉ xoá được khi không luồng nào còn giữ file.
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_file_shrunk_after_opening_is_an_error() {
        let path = model("cut");
        let mut session = Session::open(&path, 1 << 24, 0).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 600]).unwrap();
        // Cỡ file đã khác lúc mở: mở lại để đọc báo lỗi, hoặc chính lần đọc báo lỗi.
        let failed = match ExpertLoad::begin(&mut session) {
            Ok(Some(load)) => load.wait_layers(load.layers()).is_err(),
            Ok(None) => false,
            Err(_) => true,
        };
        assert!(failed);
        drop(session);
        let _ = std::fs::remove_file(&path);
    }
}
