//! Một luồng bền chạy một việc song song với luồng gọi, mỗi lần gọi một việc.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};

type Job = Box<dyn FnOnce() + Send>;

/// Tạo một lần rồi dùng lại: tạo luồng trong tiến trình đã nạp driver CUDA tốn cỡ 0,1 ms.
pub struct SideThread {
    jobs: Option<Sender<Job>>,
    done: Receiver<std::thread::Result<()>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl SideThread {
    pub fn new(name: &str) -> std::io::Result<Self> {
        let (jobs, rx) = channel::<Job>();
        let (tx, done) = channel();
        let handle = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                for job in rx {
                    if tx.send(catch_unwind(AssertUnwindSafe(job))).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            jobs: Some(jobs),
            done,
            handle: Some(handle),
        })
    }

    /// Chạy `side` trên luồng phụ trong lúc luồng này chạy `main`. Luôn đợi `side` xong rồi mới trả,
    /// kể cả khi `main` panic, nên `side` được mượn biến của caller. Panic của `side` được ném lại.
    pub fn scope<'a, R>(&mut self, side: impl FnOnce() + Send + 'a, main: impl FnOnce() -> R) -> R {
        let job: Box<dyn FnOnce() + Send + 'a> = Box::new(side);
        // SAFETY: chỉ kéo dài lifetime. Hàm này nhận kết quả của job trước khi trả hay ném tiếp
        // panic, nên mọi thứ job mượn còn sống suốt lúc nó chạy.
        let job: Job = unsafe { std::mem::transmute(job) };
        let sent = self.jobs.as_ref().expect("luồng còn mở").send(job).is_ok();
        let out = catch_unwind(AssertUnwindSafe(main));
        let side = sent.then(|| self.done.recv());
        match (out, side) {
            (Err(panic), _) | (Ok(_), Some(Ok(Err(panic)))) => resume_unwind(panic),
            (Ok(out), Some(Ok(Ok(())))) => out,
            (Ok(_), _) => panic!("luồng phụ đã dừng"),
        }
    }
}

impl Drop for SideThread {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn side_borrows_and_finishes_before_scope_returns() {
        let mut side = SideThread::new("llmk-side-test").unwrap();
        for round in 1..50usize {
            let seen = AtomicUsize::new(0);
            let mut data = vec![0usize; 8];
            let got = side.scope(
                || {
                    data.fill(round);
                    seen.store(round, Ordering::Release);
                },
                || {
                    while seen.load(Ordering::Acquire) == 0 {
                        std::hint::spin_loop();
                    }
                    round * 2
                },
            );
            assert_eq!(got, round * 2);
            assert_eq!(data, vec![round; 8]);
        }
    }

    #[test]
    fn panics_cross_over_and_the_thread_survives() {
        let mut side = SideThread::new("llmk-side-test").unwrap();
        let caught = catch_unwind(AssertUnwindSafe(|| side.scope(|| panic!("phụ"), || ())));
        assert!(caught.is_err());
        let ran = AtomicUsize::new(0);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            side.scope(|| ran.store(1, Ordering::Relaxed), || panic!("chính"))
        }));
        assert!(caught.is_err());
        assert_eq!(ran.load(Ordering::Relaxed), 1);
        assert_eq!(side.scope(|| (), || 7), 7);
    }
}
