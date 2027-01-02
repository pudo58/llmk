//! Pool luồng sống suốt phiên decode. Việc nhỏ chạy trên luồng gọi.

use llmk_consts::cpu::pool::{CHUNKS_PER_WORKER, MIN_CHUNK_BYTES, MIN_ROWS, MIN_SPLIT_BYTES, SPIN};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

type CallFn = unsafe fn(*const (), usize);

/// Trạng thái job dùng atomic: worker đang quay đọc được mà không cần khoá.
/// `func`, `call`, `n_tasks` chỉ đổi khi mọi worker đã báo `finished` cho job trước.
struct Shared {
    epoch: AtomicU64,
    shutdown: AtomicBool,
    n_tasks: AtomicUsize,
    func: AtomicPtr<()>,
    call: AtomicUsize,
    next: AtomicUsize,
    finished: AtomicUsize,
    panicked: AtomicBool,
    /// Số worker đang ngủ. Luồng gọi chỉ khoá và notify khi khác 0.
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    work: Condvar,
}

/// Con trỏ chia cho nhiều luồng. Mỗi luồng chỉ ghi một đoạn chỉ số không chồng.
pub struct RowPtr<T>(*mut T);

unsafe impl<T> Send for RowPtr<T> {}
unsafe impl<T> Sync for RowPtr<T> {}

impl<T> RowPtr<T> {
    pub fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    pub fn get(&self) -> *mut T {
        self.0
    }
}

pub struct F32Ptr(*const f32);

unsafe impl Send for F32Ptr {}
unsafe impl Sync for F32Ptr {}

impl F32Ptr {
    pub fn new(ptr: *const f32) -> Self {
        Self(ptr)
    }

    pub fn get(&self) -> *const f32 {
        self.0
    }
}

/// Con trỏ ghi byte dùng chung giữa các luồng; mỗi luồng chỉ ghi phần của mình.
pub(crate) struct BytePtr(*mut u8);

// SAFETY: người dùng bảo đảm các phần ghi không chồng nhau.
unsafe impl Send for BytePtr {}
// SAFETY: như trên.
unsafe impl Sync for BytePtr {}

impl BytePtr {
    pub(crate) fn new(ptr: *mut u8) -> Self {
        Self(ptr)
    }

    pub(crate) fn get(&self) -> *mut u8 {
        self.0
    }
}

pub struct SrcPtr(*const u8);

unsafe impl Send for SrcPtr {}
unsafe impl Sync for SrcPtr {}

impl SrcPtr {
    pub fn new(ptr: *const u8) -> Self {
        Self(ptr)
    }

    pub fn get(&self) -> *const u8 {
        self.0
    }
}

/// Như `map_rows`, nhưng chia theo byte trọng số `weight_bytes` của cả `rows` hàng.
/// GEMV ít hàng mà hàng dài (260×8192) vẫn được chia đủ cho mọi worker.
pub fn map_rows_bytes<F>(rows: usize, weight_bytes: usize, run: &F)
where
    F: Fn(usize, usize) + Sync,
{
    if rows == 0 {
        return;
    }
    let inside = IN_JOB.with(|flag| flag.get());
    if inside || weight_bytes < MIN_SPLIT_BYTES {
        run(0, rows);
        return;
    }
    WorkerPool::with_current(|pool| match pool {
        Some(pool) if pool.workers > 1 => {
            let row_bytes = (weight_bytes / rows).max(1);
            let min_each = MIN_CHUNK_BYTES.div_ceil(row_bytes).max(1);
            let chunks = (rows / min_each)
                .min(pool.workers * CHUNKS_PER_WORKER)
                .max(1);
            if chunks <= 1 {
                run(0, rows);
                return;
            }
            let base = rows / chunks;
            let rem = rows % chunks;
            pool.join_n(chunks, &|c| {
                let start = c * base + c.min(rem);
                let width = base + usize::from(c < rem);
                run(start, start + width);
            });
        }
        _ => run(0, rows),
    });
}

/// Chia `n` phần độc lập cho pool đang cài, kể cả khi `n` nhỏ hơn ngưỡng GEMV.
/// Một phần, hoặc đang ở trong job khác, thì chạy trên luồng này.
pub fn parallel_for<F>(n: usize, run: &F)
where
    F: Fn(usize, usize) + Sync,
{
    let inside = IN_JOB.with(|flag| flag.get());
    if inside {
        run(0, n);
        return;
    }
    WorkerPool::with_current(|pool| match pool {
        Some(pool) => pool.join_ranges_at(n, 2, 1, run),
        None => run(0, n),
    });
}

pub struct WorkerPool {
    shared: Arc<Shared>,
    workers: usize,
    handles: Vec<JoinHandle<()>>,
    /// Mỗi lúc chỉ một `join_n` dùng `State`. Không có khoá này, hai luồng cùng gọi
    /// `join_n` sẽ ghi đè `func` của nhau và một lời gọi có thể trả về khi worker còn
    /// chạy closure trên stack của nó.
    job: Mutex<()>,
}

thread_local! {
    static CURRENT: Cell<*const WorkerPool> = const { Cell::new(std::ptr::null()) };
}

thread_local! {
    static IN_JOB: Cell<bool> = const { Cell::new(false) };
}

impl WorkerPool {
    pub fn new(workers: usize) -> Self {
        let workers = workers.max(1);
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            n_tasks: AtomicUsize::new(0),
            func: AtomicPtr::new(std::ptr::null_mut()),
            call: AtomicUsize::new(noop_call as CallFn as usize),
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            work: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        // Một "worker" là luồng gọi. Các luồng nền là workers - 1, tổng cộng `workers` người lấy việc.
        let background = workers - 1;
        for _ in 0..background {
            let shared = Arc::clone(&shared);
            handles.push(
                std::thread::Builder::new()
                    .name("llmk-gemv".into())
                    .spawn(move || worker_loop(shared))
                    .expect("tạo luồng gemv"),
            );
        }
        Self {
            shared,
            workers,
            handles,
            job: Mutex::new(()),
        }
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Gắn pool vào luồng này trong lúc chạy `f`. GEMV trên luồng này được chia hàng.
    pub fn install<R>(&self, f: impl FnOnce() -> R) -> R {
        CURRENT.with(|slot| {
            let prev = slot.get();
            slot.set(std::ptr::from_ref(self));
            let _guard = TlsGuard { prev };
            f()
        })
    }

    pub fn with_current<R>(f: impl FnOnce(Option<&WorkerPool>) -> R) -> R {
        CURRENT.with(|slot| {
            let ptr = slot.get();
            if ptr.is_null() {
                f(None)
            } else {
                // SAFETY: `install` trên luồng này giữ pool sống đến khi closure trả về.
                f(Some(unsafe { &*ptr }))
            }
        })
    }

    pub fn join_n<F>(&self, n: usize, f: &F)
    where
        F: Fn(usize) + Sync,
    {
        if n == 0 {
            return;
        }
        // Gọi lồng từ bên trong một job: worker đang bận job ngoài, chạy luôn trên luồng này.
        let nested = IN_JOB.with(|flag| flag.get());
        if self.workers <= 1 || n == 1 || nested {
            for i in 0..n {
                f(i);
            }
            return;
        }
        // Khoá bị poison chỉ khi một job trước panic; `State` đã được dọn trước khi panic.
        let _job = self.job.lock().unwrap_or_else(|err| err.into_inner());
        let shared = &*self.shared;
        // Mọi worker đã báo `finished` cho job trước, không ai còn đọc các ô này.
        shared.panicked.store(false, Ordering::Relaxed);
        shared.next.store(0, Ordering::Relaxed);
        shared.finished.store(0, Ordering::Relaxed);
        shared.n_tasks.store(n, Ordering::Relaxed);
        shared.func.store(
            std::ptr::from_ref(f).cast::<()>().cast_mut(),
            Ordering::Relaxed,
        );
        shared
            .call
            .store(call_fn::<F> as CallFn as usize, Ordering::Relaxed);
        // SeqCst cặp với `sleepers` trong `wait_epoch`: hoặc worker thấy epoch mới,
        // hoặc luồng gọi thấy worker đang ngủ và đánh thức nó.
        shared.epoch.fetch_add(1, Ordering::SeqCst);
        if shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = shared.lock.lock().unwrap_or_else(|err| err.into_inner());
            shared.work.notify_all();
        }
        // Luồng gọi cũng lấy việc, nếu không pool chỉ có nền sẽ thiếu một slot finished.
        run_available(shared);
        shared.finished.fetch_add(1, Ordering::AcqRel);
        let start = Instant::now();
        let mut spins = 0u32;
        while shared.finished.load(Ordering::Acquire) < self.workers {
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(256) && start.elapsed() > SPIN {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        shared.func.store(std::ptr::null_mut(), Ordering::Relaxed);
        if shared.panicked.load(Ordering::Relaxed) {
            panic!("worker gemv panic");
        }
    }

    pub fn join_ranges<F>(&self, len: usize, f: &F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.join_ranges_at(len, MIN_ROWS, 64, f);
    }

    fn join_ranges_at<F>(&self, len: usize, min: usize, min_each: usize, f: &F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if len == 0 {
            return;
        }
        if self.workers <= 1 || len < min {
            f(0, len);
            return;
        }
        let chunks = self.workers.min(len / min_each.max(1)).max(1);
        if chunks <= 1 {
            f(0, len);
            return;
        }
        let base = len / chunks;
        let rem = len % chunks;
        self.join_n(chunks, &|c| {
            let start = c * base + c.min(rem);
            let width = base + usize::from(c < rem);
            f(start, start + width);
        });
    }
}

struct JobGuard;

impl Drop for JobGuard {
    fn drop(&mut self) {
        IN_JOB.with(|flag| flag.set(false));
    }
}

struct TlsGuard {
    prev: *const WorkerPool,
}

impl Drop for TlsGuard {
    fn drop(&mut self) {
        CURRENT.with(|slot| slot.set(self.prev));
    }
}

unsafe fn noop_call(_ptr: *const (), _i: usize) {}

unsafe fn call_fn<F: Fn(usize)>(ptr: *const (), i: usize) {
    // SAFETY: `join_n` đặt `ptr` từ `&F` cùng kiểu `F` với `call_fn::<F>`, và chờ mọi worker
    // xong trước khi closure ra khỏi phạm vi.
    let f = unsafe { &*ptr.cast::<F>() };
    f(i);
}

fn run_available(shared: &Shared) {
    IN_JOB.with(|flag| flag.set(true));
    let _guard = JobGuard;
    // Acquire sau khi thấy epoch mới (Acquire/SeqCst), nên đọc đúng job hiện hành.
    let raw = shared.call.load(Ordering::Acquire);
    // SAFETY: `call` chỉ từng chứa giá trị `CallFn as usize`.
    let call_ptr = unsafe { std::mem::transmute::<usize, CallFn>(raw) };
    let call = (
        call_ptr,
        shared.func.load(Ordering::Acquire).cast_const(),
        shared.n_tasks.load(Ordering::Acquire),
    );
    loop {
        let i = shared.next.fetch_add(1, Ordering::Relaxed);
        if i >= call.2 {
            break;
        }
        let jumped = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `func` trỏ tới closure của `join_n`, còn sống đến khi mọi worker xong.
            unsafe { (call.0)(call.1, i) }
        }));
        if let Err(payload) = jumped {
            // Không huỷ payload: hàm huỷ của nó mà panic thì luồng này thoát trước khi báo `finished`, trong
            // lúc luồng khác còn dùng closure.
            std::mem::forget(payload);
            shared.panicked.store(true, Ordering::Relaxed);
        }
    }
}

fn worker_loop(shared: Arc<Shared>) {
    let mut seen = 0u64;
    while let Some(epoch) = wait_epoch(&shared, seen) {
        seen = epoch;
        run_available(&shared);
        shared.finished.fetch_add(1, Ordering::AcqRel);
    }
}

/// Quay chờ epoch khác `seen` trong `SPIN`, rồi ngủ. `None` khi pool đóng.
fn wait_epoch(shared: &Shared, seen: u64) -> Option<u64> {
    let start = Instant::now();
    let mut spins = 0u32;
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            return None;
        }
        let epoch = shared.epoch.load(Ordering::Acquire);
        if epoch != seen {
            return Some(epoch);
        }
        std::hint::spin_loop();
        spins = spins.wrapping_add(1);
        if spins.is_multiple_of(256) && start.elapsed() > SPIN {
            break;
        }
    }
    let mut guard = shared.lock.lock().unwrap_or_else(|err| err.into_inner());
    shared.sleepers.fetch_add(1, Ordering::SeqCst);
    let out = loop {
        if shared.shutdown.load(Ordering::SeqCst) {
            break None;
        }
        let epoch = shared.epoch.load(Ordering::SeqCst);
        if epoch != seen {
            break Some(epoch);
        }
        guard = shared
            .work
            .wait(guard)
            .unwrap_or_else(|err| err.into_inner());
    };
    shared.sleepers.fetch_sub(1, Ordering::SeqCst);
    drop(guard);
    out
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self
                .shared
                .lock
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            self.shared.work.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Payload của panic tự panic khi huỷ: job vẫn kết thúc đủ, và pool dùng tiếp được.
    #[test]
    fn a_panicking_payload_cannot_skip_the_barrier() {
        struct Bomb;
        impl Drop for Bomb {
            fn drop(&mut self) {
                panic!("payload");
            }
        }
        let pool = WorkerPool::new(2);
        let both = std::sync::Barrier::new(2);
        let caller = std::thread::current().id();
        for on_caller in [true, false] {
            let job = |_| {
                both.wait();
                if (std::thread::current().id() == caller) == on_caller {
                    std::panic::panic_any(Bomb);
                }
            };
            let result = catch_unwind(AssertUnwindSafe(|| pool.join_n(2, &job)));
            assert!(result.is_err());
            assert!(pool.shared.func.load(Ordering::Acquire).is_null());
            assert_eq!(pool.shared.finished.load(Ordering::Acquire), 2);
            pool.join_n(2, &|_| {});
        }
    }

    #[test]
    fn join_covers_every_index_once() {
        let pool = WorkerPool::new(4);
        let hits = std::sync::atomic::AtomicUsize::new(0);
        let seen = std::sync::Mutex::new(vec![0u8; 32]);
        pool.join_n(32, &|i| {
            seen.lock().unwrap()[i] = 1;
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 32);
        assert!(seen.lock().unwrap().iter().all(|v| *v == 1));
    }

    #[test]
    fn concurrent_joins_do_not_mix_jobs() {
        let pool = WorkerPool::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..50 {
                        let hits = AtomicUsize::new(0);
                        pool.join_n(16, &|_| {
                            hits.fetch_add(1, Ordering::Relaxed);
                        });
                        assert_eq!(hits.load(Ordering::Relaxed), 16);
                    }
                });
            }
        });
    }

    #[test]
    fn nested_join_runs_inline() {
        let pool = WorkerPool::new(4);
        let hits = AtomicUsize::new(0);
        pool.join_n(4, &|_| {
            pool.join_n(3, &|_| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(hits.load(Ordering::Relaxed), 12);
    }

    #[test]
    fn small_range_stays_on_caller() {
        let pool = WorkerPool::new(4);
        pool.join_ranges(3, &|start, end| {
            assert_eq!((start, end), (0, 3));
        });
    }
}
