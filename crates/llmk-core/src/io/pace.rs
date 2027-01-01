//! Canh tốc độ đọc của ổ chứa model, để báo khi ổ đứng.
//!
//! Có ổ SSD đang đọc 3,6 GB/s thì tụt còn 0,06 GB/s trong vài phút rồi tự hồi. Lúc đó llmk trông như bị treo, nên
//! phải nói cho người dùng biết nó đang đợi gì. Chỉ báo, không đổi cách đọc.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use llmk_consts::engine::io::pace::{BACK, LEAST, PATIENCE, SLOW, SPAN};

/// Điều cần báo. Tốc độ tính bằng byte mỗi giây; `best` là 0 khi chưa đo được lúc nào nhanh.
#[derive(Debug, PartialEq)]
enum News {
    Slow { rate: f64, best: f64 },
    Back { rate: f64 },
}

#[derive(Default)]
struct Pace {
    /// Số lần đọc đang chạy, và lúc `busy` được tính tới.
    open: usize,
    at: Duration,
    /// Cửa sổ đang đo: bắt đầu lúc nào, có ai đang đọc trong bao lâu, xong bao nhiêu byte.
    from: Option<Duration>,
    busy: Duration,
    bytes: u64,
    best: f64,
    slow: bool,
}

impl Pace {
    fn begin(&mut self, now: Duration) {
        self.count(now);
        self.from.get_or_insert(now);
        self.open += 1;
    }

    fn end(&mut self, now: Duration, bytes: usize) -> Option<News> {
        self.count(now);
        self.open -= 1;
        self.bytes += bytes as u64;
        let wall = now.saturating_sub(self.from?);
        if wall < SPAN {
            return None;
        }
        self.from = (self.open > 0).then_some(now);
        let busy = std::mem::take(&mut self.busy);
        let bytes = std::mem::take(&mut self.bytes);
        // Đọc lác đác thì ổ hay ngủ giữa hai lần, không nói lên tốc độ của nó.
        if busy * 2 < wall {
            return None;
        }
        let rate = bytes as f64 / busy.as_secs_f64();
        self.best = self.best.max(rate);
        if !self.slow && rate < SLOW {
            self.slow = true;
            let best = if self.best > BACK { self.best } else { 0.0 };
            return Some(News::Slow { rate, best });
        }
        if self.slow && rate > BACK {
            self.slow = false;
            return Some(News::Back { rate });
        }
        None
    }

    fn count(&mut self, now: Duration) {
        if self.open > 0 {
            self.busy += now.saturating_sub(self.at);
        }
        self.at = now;
    }
}

fn say(news: &News) -> String {
    let speed = |rate: f64| {
        if rate < 1e9 {
            format!("{:.0} MB/s", rate / 1e6)
        } else {
            format!("{:.1} GB/s", rate / 1e9)
        }
    };
    match news {
        News::Slow { rate, best } if *best > 0.0 => llmk_env::text!(
            "llmk: ổ đĩa đang đọc rất chậm, {} (lúc nhanh nhất {}). llmk vẫn chạy, chỉ đang đợi ổ",
            "llmk: the drive is reading very slowly, {} (fastest so far {}). llmk is still running, it is only waiting for the drive",
            speed(*rate),
            speed(*best)
        ),
        News::Slow { rate, .. } => llmk_env::text!(
            "llmk: ổ đĩa đang đọc rất chậm, {}. llmk vẫn chạy, chỉ đang đợi ổ",
            "llmk: the drive is reading very slowly, {}. llmk is still running, it is only waiting for the drive",
            speed(*rate)
        ),
        News::Back { rate } => llmk_env::text!(
            "llmk: ổ đĩa đã đọc nhanh lại, {}",
            "llmk: the drive is reading fast again, {}",
            speed(*rate)
        ),
    }
}

/// Chạy một lần đọc và tính nó vào tốc độ của ổ. Lần đọc nhỏ thì bỏ qua.
pub(super) fn timed<T>(len: usize, bytes: impl Fn(&T) -> usize, read: impl FnOnce() -> T) -> T {
    static PACE: Mutex<Option<Pace>> = Mutex::new(None);
    static ZERO: OnceLock<Instant> = OnceLock::new();
    if len < LEAST {
        return read();
    }
    let zero = *ZERO.get_or_init(Instant::now);
    let with = |f: &dyn Fn(&mut Pace) -> Option<News>| {
        let mut pace = PACE.lock().unwrap_or_else(|e| e.into_inner());
        f(pace.get_or_insert_default())
    };
    with(&|pace| {
        pace.begin(zero.elapsed());
        None
    });
    let out = read();
    let got = bytes(&out);
    if let Some(news) = with(&|pace| pace.end(zero.elapsed(), got)) {
        eprintln!("{}", say(&news));
    }
    out
}

/// Nhắc một lần nếu việc nạp trọng số còn dở sau `PATIENCE`. Trọng số cố định đọc qua ánh xạ file nên `timed` không
/// thấy chúng. Bỏ giá trị này là xong việc.
pub struct LoadWatch {
    done: Option<std::sync::mpsc::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl LoadWatch {
    pub fn start() -> Self {
        Self::with(PATIENCE, || {
            llmk_env::say!(
                "llmk: nạp trọng số đã quá {} giây, ổ đĩa đang đọc chậm. llmk vẫn chạy, chỉ đang đợi ổ",
                "llmk: loading weights has taken over {} seconds, the drive is reading slowly. llmk is still running, it is only waiting for the drive",
                PATIENCE.as_secs()
            );
        })
    }

    fn with(patience: Duration, tell: impl FnOnce() + Send + 'static) -> Self {
        let (done, wait) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new().name("llmk-doi-o".into());
        let thread = thread.spawn(move || {
            if wait.recv_timeout(patience) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                tell();
            }
        });
        Self {
            done: Some(done),
            thread: thread.ok(),
        }
    }
}

impl Drop for LoadWatch {
    fn drop(&mut self) {
        drop(self.done.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sáu luồng đọc liền nhau, mỗi lần 1 MiB mất `ms`, trong `secs` giây kể từ `from`.
    fn load(pace: &mut Pace, from: f64, secs: f64, ms: f64) -> Vec<News> {
        let (mut news, mut at) = (Vec::new(), from);
        let time = Duration::from_secs_f64;
        (0..6).for_each(|_| pace.begin(time(at)));
        while at < from + secs {
            at += ms / 1e3;
            for _ in 0..6 {
                news.extend(pace.end(time(at), 1 << 20));
                pace.begin(time(at));
            }
        }
        (0..6).for_each(|_| news.extend(pace.end(time(at), 0)));
        news
    }

    #[test]
    fn a_stall_is_told_once_and_so_is_its_end() {
        let mut pace = Pace::default();
        assert_eq!(load(&mut pace, 0.0, 20.0, 1.7), []);
        // Số đo thật của một ổ lúc đứng: mỗi lần đọc 1 MiB mất 100 ms.
        let news = load(&mut pace, 20.0, 60.0, 100.0);
        let [News::Slow { rate, best }] = news[..] else {
            panic!("{news:?}");
        };
        assert!((6e7..7e7).contains(&rate) && best > 3e9, "{rate} {best}");
        let news = load(&mut pace, 81.0, 20.0, 1.7);
        assert!(matches!(news[..], [News::Back { .. }]), "{news:?}");
        assert!(say(&news[0]).contains("GB/s"));
    }

    #[test]
    fn only_a_long_load_is_told() {
        use std::sync::atomic::{AtomicU32, Ordering};
        static TOLD: AtomicU32 = AtomicU32::new(0);
        let tell = || {
            TOLD.fetch_add(1, Ordering::Relaxed);
        };
        drop(LoadWatch::with(Duration::from_secs(60), tell));
        assert_eq!(TOLD.load(Ordering::Relaxed), 0);
        let slow = LoadWatch::with(Duration::from_millis(5), tell);
        std::thread::sleep(Duration::from_millis(200));
        drop(slow);
        assert_eq!(TOLD.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn scattered_reads_say_nothing() {
        let mut pace = Pace::default();
        // Ổ vừa ngủ dậy trả 1 MiB trong 18 ms, cứ 100 ms mới có một lần đọc.
        for i in 0..600 {
            let at = Duration::from_millis(100 * i);
            pace.begin(at);
            let end = at + Duration::from_millis(18);
            assert_eq!(pace.end(end, 1 << 20), None, "{i}");
        }
    }

    #[test]
    fn a_disk_that_starts_slow_is_told_without_a_best() {
        let mut pace = Pace::default();
        let news = load(&mut pace, 0.0, 10.0, 100.0);
        assert!(
            matches!(news[..], [News::Slow { best: 0.0, .. }]),
            "{news:?}"
        );
        assert!(!say(&news[0]).contains("nhanh nhất"));
    }
}
