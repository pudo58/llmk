//! Pool luồng sống suốt phiên decode. Việc nhỏ chạy trên luồng gọi.

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

const MIN_ROWS: usize = 1024;

struct FnPtr(*const ());

unsafe impl Send for FnPtr {}
unsafe impl Sync for FnPtr {}

struct State {
    epoch: u64,
    shutdown: bool,
    n_tasks: usize,
    finished: usize,
    func: FnPtr,
    call: unsafe fn(*const (), usize),
}

struct Shared {
    state: Mutex<State>,
    work: Condvar,
    done: Condvar,
    next: AtomicUsize,
    panicked: AtomicBool,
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

pub fn map_rows<F>(rows: usize, run: &F)
where
    F: Fn(usize, usize) + Sync,
{
    let inside = IN_JOB.with(|flag| flag.get());
    if inside {
        run(0, rows);
        return;
    }
    WorkerPool::with_current(|pool| match pool {
        Some(pool) => pool.join_ranges(rows, run),
        None => run(0, rows),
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
            state: Mutex::new(State {
                epoch: 0,
                shutdown: false,
                n_tasks: 0,
                finished: 0,
                func: FnPtr(std::ptr::null()),
                call: noop_call,
            }),
            work: Condvar::new(),
            done: Condvar::new(),
            next: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        // Một "worker" là luồng gọi. Các luồng nền là workers - 1, tổng cộng `workers` người lấy việc.
        let background = workers - 1;
        for _ in 0..background {
            let shared = Arc::clone(&shared);
            handles.push(
                std::thread::Builder::new()
                    .name("llmk-gemv".into())
                    .spawn(move || worker_loop(shared, workers))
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
        self.shared.panicked.store(false, Ordering::Relaxed);
        self.shared.next.store(0, Ordering::Relaxed);
        {
            let mut guard = self.shared.state.lock().expect("pool");
            guard.n_tasks = n;
            guard.finished = 0;
            guard.func = FnPtr(std::ptr::from_ref(f).cast());
            guard.call = call_fn::<F>;
            guard.epoch = guard.epoch.wrapping_add(1);
            self.shared.work.notify_all();
        }
        // Luồng gọi cũng lấy việc, nếu không pool chỉ có nền sẽ thiếu một slot finished.
        run_available(&self.shared);
        {
            let mut guard = self.shared.state.lock().expect("pool");
            guard.finished += 1;
            if guard.finished == self.workers {
                self.shared.done.notify_one();
            }
            while guard.finished < self.workers {
                guard = self.shared.done.wait(guard).expect("pool");
            }
            guard.func = FnPtr(std::ptr::null());
        }
        if self.shared.panicked.load(Ordering::Relaxed) {
            panic!("worker gemv panic");
        }
    }

    pub fn join_ranges<F>(&self, len: usize, f: &F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if len == 0 {
            return;
        }
        if self.workers <= 1 || len < MIN_ROWS {
            f(0, len);
            return;
        }
        let chunks = self.workers.min(len);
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
    let call = {
        let guard = shared.state.lock().expect("pool");
        (guard.call, guard.func.0, guard.n_tasks)
    };
    loop {
        let i = shared.next.fetch_add(1, Ordering::Relaxed);
        if i >= call.2 {
            break;
        }
        let jumped = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `func` trỏ tới closure của `join_n`, còn sống đến khi mọi worker xong.
            unsafe { (call.0)(call.1, i) }
        }));
        if jumped.is_err() {
            shared.panicked.store(true, Ordering::Relaxed);
        }
    }
}

fn worker_loop(shared: Arc<Shared>, nworkers: usize) {
    let mut seen = 0u64;
    loop {
        let epoch = {
            let mut guard = shared.state.lock().expect("pool");
            while guard.epoch == seen && !guard.shutdown {
                guard = shared.work.wait(guard).expect("pool");
            }
            if guard.shutdown {
                return;
            }
            seen = guard.epoch;
            guard.epoch
        };
        let _ = epoch;
        run_available(&shared);
        let mut guard = shared.state.lock().expect("pool");
        guard.finished += 1;
        if guard.finished == nworkers {
            shared.done.notify_one();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut guard = self.shared.state.lock().expect("pool");
            guard.shutdown = true;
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
