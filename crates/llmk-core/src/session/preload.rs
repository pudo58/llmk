//! Nạp mọi expert vào RAM trên luồng nền. Ai cần expert nào thì chỉ đợi expert đó
//! (`LazyExperts`), nên model trả lời được trước khi nạp xong.
//!
//! Việc nền đọc không đệm, để page cache không giữ thêm một bản và đẩy ứng dụng khác ra đĩa. Việc gấp
//! là các lần đọc nhỏ rải rác. Windows đồng bộ page cache ở mỗi lần đọc không đệm của file đang ánh
//! xạ, nên đọc nhỏ phải đi qua page cache: 3,5 thay vì 1,7 GB/s trên NVMe MSI M450.

use std::sync::Arc;

use llmk_consts::engine::io::LOAD_NEAR_THREADS;

use super::*;
use crate::cache::{CacheError, GivePlan, Given, LazyExperts, LazySlots, LoadJob, RandomRead};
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
            return Err(CacheError::Io(llmk_env::text!(
                "preload {total} expert nhưng cache chỉ có {} slot",
                "preload of {total} experts but the cache has only {} slots",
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
        let mut load = Self {
            bytes: all.left(),
            since: std::time::Instant::now(),
            all,
            threads: Vec::new(),
        };
        load.start_readers(session)?;
        Ok(Some(load))
    }

    /// Mở đủ luồng đọc. Luồng nào hết việc thì đã tự nghỉ.
    fn start_readers(&mut self, session: &Session) -> Result<(), SessionError> {
        let far_limit = load_reads();
        let reader = session.expert_cache.reader();
        let io = |err: std::io::Error| CacheError::Io(err.to_string());
        self.threads.retain(|thread| !thread.is_finished());
        let missing = far_limit
            .max(LOAD_NEAR_THREADS)
            .saturating_sub(self.threads.len());
        if missing == 0 {
            return Ok(());
        }
        for far in reader.open_bulk(missing, self.left()).map_err(io)? {
            let reader = Reader {
                all: self.all.clone(),
                near: reader.reopen_buffered().map_err(io)?,
                far,
                far_limit,
            };
            let thread = std::thread::Builder::new()
                .name("llmk-nap-expert".into())
                .spawn(move || reader.run())
                .map_err(io)?;
            self.threads.push(thread);
        }
        Ok(())
    }

    /// Chọn expert để `give`: `plan.first` trước, rồi expert lâu chưa dùng nhất.
    pub fn pick(&self, session: &Session, plan: &GivePlan<'_>) -> Given {
        session.expert_cache.to_give(plan)
    }

    /// Trả RAM của `given` cho hệ điều hành. Từ đây expert chỉ được đọc khi có người cần, tới khi
    /// `take_back`. Trả số byte đã nhường.
    ///
    /// # Safety
    /// `given` vừa do `pick` trên chính `session` này chọn, không vùng nào của nó còn ghim với CUDA, và card
    /// không còn lệnh chép nào đọc chúng.
    pub unsafe fn give(
        &mut self,
        session: &mut Session,
        given: Given,
    ) -> Result<u64, SessionError> {
        if given.experts.is_empty() {
            return Ok(0);
        }
        // SAFETY: `&mut Session` nên không ai mượn byte của expert; phần card do caller bảo đảm.
        let given = unsafe { self.all.forget(given.experts) };
        self.start_readers(session)
            .inspect_err(|_| self.all.stop())?;
        Ok(given)
    }

    /// Nạp lại những expert đã trả RAM.
    pub fn take_back(&self) {
        self.all.hold(false);
    }

    /// Đang nhường RAM.
    pub fn giving(&self) -> bool {
        self.all.holding()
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

/// Phần `Session` nhìn thấy khi đang nhường RAM.
pub trait ShareRam {
    /// Đang nhường RAM (`ExpertLoad::give`): expert chưa có trong RAM chỉ được đọc khi có người cần.
    fn giving_ram(&self) -> bool;

    /// `key` đang nằm trong RAM, dùng thì không phải đọc đĩa.
    fn in_ram(&self, key: ExpertKey) -> bool;

    /// Trả ngay phần RAM của các expert `keys` vừa đọc xong. Expert còn người giữ thì bỏ qua.
    ///
    /// # Safety
    /// Như `ExpertLoad::give`.
    unsafe fn drop_ram(&mut self, keys: &[ExpertKey]);

    /// Expert `keys` nhường chỗ trước mọi expert khác khi cache RAM đầy.
    fn cool_experts(&mut self, keys: &[ExpertKey]);
}

impl ShareRam for Session {
    fn cool_experts(&mut self, keys: &[ExpertKey]) {
        self.expert_cache.cool(keys);
    }

    fn giving_ram(&self) -> bool {
        self.expert_cache.giving()
    }

    fn in_ram(&self, key: ExpertKey) -> bool {
        match self.expert_cache.place(key) {
            Some((all, expert, _)) => all.held(expert) > 0,
            None => self.expert_cache.contains(key),
        }
    }

    unsafe fn drop_ram(&mut self, keys: &[ExpertKey]) {
        let cache = &self.expert_cache;
        let idle = |key: &ExpertKey| {
            let (all, expert, busy) = cache.place(*key)?;
            (!busy && all.held(expert) > 0).then_some(expert)
        };
        let experts: Vec<usize> = keys.iter().filter_map(idle).collect();
        if !experts.is_empty()
            && let Some((all, _, _)) = keys.iter().find_map(|key| cache.place(*key))
        {
            // SAFETY: `&mut Session` nên không ai mượn byte; phần card do caller bảo đảm.
            unsafe { all.forget(experts) };
        }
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
            .with_experts_stream(&batch, &[], |stream| {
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
    fn experts_given_back_are_read_again() {
        let path = model("nhuong");
        let mut session = Session::open(&path, 1 << 24, 0).unwrap();
        let mut load = ExpertLoad::begin(&mut session).unwrap().unwrap();
        load.wait_layers(load.layers()).unwrap();
        let key = |layer, expert| ExpertKey { layer, expert };
        let every = || (0..LAYERS).flat_map(|l| (0..EXPERTS as u32).map(move |e| key(l, e)));
        let one = 24_000 / EXPERTS as u64;
        // Expert dùng gần nhất ở lại; expert card đang giữ đi trước dù vừa dùng.
        let hot: Vec<ExpertKey> = (0..20).map(|e| key(4, e)).collect();
        session.with_experts(&hot, |_| Ok(())).unwrap();
        let first = &hot[..5];
        let all = |_, _| true;
        let plan = |first, most, bytes, loose| GivePlan {
            first,
            most,
            bytes,
            loose,
        };
        // Hết hạn mức thì expert card đang giữ ở lại; vùng đang ghim cũng vậy.
        let few = load.pick(&session, &plan(first, 2, u64::MAX, &all));
        assert_eq!((few.twins.len(), few.bytes), (2, one * 197));
        assert_eq!(
            load.pick(&session, &plan(first, 5, 1, &|_, _| false)).bytes,
            0
        );
        let pick = load.pick(&session, &plan(first, 5, one * 180, &all));
        assert_eq!(pick.twins, hot[..5]);
        // SAFETY: không có card trong test này.
        let given = unsafe { load.give(&mut session, pick) }.unwrap();
        assert_eq!((given, load.left()), (one * 180, one * 180));
        assert!(load.giving());
        assert!(!session.in_ram(hot[0]) && session.in_ram(hot[19]));
        // Đang nhường thì cần expert nào đọc expert đó, kể cả khi cần cả lớp.
        check(&session, &path, [key(0, 3), key(4, 0)].into_iter());
        assert_eq!(load.left(), one * 178);
        let layer: Vec<ExpertKey> = (0..EXPERTS as u32).map(|e| key(2, e)).collect();
        session.with_experts(&layer, |_| Ok(())).unwrap();
        check(&session, &path, layer.iter().copied());
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(load.left(), one * 138);
        // Trả ngay những expert vừa đọc.
        assert!(session.giving_ram() && session.in_ram(layer[7]));
        // SAFETY: như trên.
        unsafe { session.drop_ram(&layer) };
        assert!(!session.in_ram(layer[7]) && session.in_ram(hot[19]));
        assert_eq!(load.left(), one * 178);
        // Lấy lại: nạp đủ như cũ, rồi nhường thêm lần nữa vẫn đúng.
        load.take_back();
        load.wait_layers(load.layers()).unwrap();
        assert!(load.left() == 0 && !load.giving());
        check(&session, &path, every());
        // SAFETY: như trên.
        let given = unsafe {
            let pick = load.pick(&session, &plan(&[], 0, u64::MAX, &all));
            load.give(&mut session, pick)
        }
        .unwrap();
        assert_eq!(given, one * 200);
        check(&session, &path, every());
        drop(load);
        drop(session);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn restart_failure_stops_waiters() {
        let path = model("restart");
        let mut session = Session::open(&path, 1 << 24, 0).unwrap();
        let mut load = ExpertLoad::begin(&mut session).unwrap().unwrap();
        load.wait_layers(load.layers()).unwrap();
        for thread in load.threads.drain(..) {
            thread.join().unwrap();
        }
        let key = ExpertKey {
            layer: 0,
            expert: 1,
        };
        let given = load.pick(
            &session,
            &GivePlan {
                first: &[key, key],
                most: 2,
                bytes: 1200,
                loose: &|_, _| true,
            },
        );
        assert_eq!(given.twins, [key]);
        std::fs::remove_file(&path).unwrap();
        // SAFETY: không có card trong test này.
        assert!(unsafe { load.give(&mut session, given) }.is_err());
        assert!(load.wait_layers(load.layers()).is_err());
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
