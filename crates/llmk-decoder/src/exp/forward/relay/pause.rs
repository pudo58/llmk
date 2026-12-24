//! Cho tiếp sức nghỉ sau khi CPU trả lời quá chậm, và chạy lại khi máy đã trôi chảy.

use llmk_consts::decoder::exp::forward::pause::{
    CALM, DOUBLINGS, REREAD_SHARE, SMOOTH_MS, SMOOTH_TOKENS,
};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Duration;

/// Mỗi lần nghẽn làm hỏng một token và phải nạp lại một phần chuỗi, nên chỉ chạy lại sau nhiều token
/// trôi chảy liên tiếp. Nghẽn lại sớm thì lần sau nghỉ gấp đôi.
#[derive(Default)]
pub(super) struct Pause {
    /// Còn phải thấy chừng này token trôi chảy. 0 là đang tiếp sức.
    left: AtomicU32,
    /// `left` lúc bắt đầu nghỉ, để đếm lại khi gặp token chậm.
    full: AtomicU32,
    /// Số lần nghẽn chưa được bỏ qua.
    strikes: AtomicU32,
    /// Số token tiếp sức yên ổn kể từ lần nghẽn gần nhất.
    calm: AtomicU32,
}

impl Pause {
    pub(super) fn on(&self) -> bool {
        self.left.load(Relaxed) != 0
    }

    /// CPU vừa không kịp trả lời.
    pub(super) fn start(&self) {
        self.calm.store(0, Relaxed);
        let strikes = self.strikes.fetch_add(1, Relaxed);
        let need = SMOOTH_TOKENS << strikes.min(DOUBLINGS);
        self.full.store(need, Relaxed);
        self.left.store(need, Relaxed);
    }

    /// Lần nghẽn vừa rồi phải nạp lại `tokens` token: đắt thì nghỉ lâu hơn.
    pub(super) fn cost(&self, tokens: usize) {
        let share = u32::try_from(tokens / REREAD_SHARE).unwrap_or(u32::MAX);
        let need = self.full.load(Relaxed).max(share);
        self.full.store(need, Relaxed);
        self.left.store(need, Relaxed);
    }

    /// Một token đường thường vừa xong trong lúc nghỉ. `true` khi đây là token cuối phải đợi.
    pub(super) fn waited(&self, spent: Duration) -> bool {
        let left = self.left.load(Relaxed);
        if left == 0 {
            return false;
        }
        let next = if spent < Duration::from_millis(SMOOTH_MS) {
            left - 1
        } else {
            self.full.load(Relaxed)
        };
        self.left.store(next, Relaxed);
        next == 0
    }

    /// Một token tiếp sức vừa xong. Yên ổn đủ lâu thì các lần nghẽn cũ không còn được tính.
    pub(super) fn relayed(&self) {
        if self.strikes.load(Relaxed) != 0 && self.calm.fetch_add(1, Relaxed) + 1 >= CALM {
            self.strikes.store(0, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUICK: Duration = Duration::from_millis(20);
    const SLOW: Duration = Duration::from_millis(SMOOTH_MS);

    /// Số token đường thường cho tới khi tiếp sức chạy lại.
    fn wait(pause: &Pause) -> u32 {
        let mut n = 0;
        while pause.on() {
            n += 1;
            assert_eq!(pause.waited(QUICK), !pause.on());
        }
        n
    }

    #[test]
    fn a_stall_rests_and_then_resumes() {
        let pause = Pause::default();
        assert!(!pause.on());
        assert!(!pause.waited(QUICK));
        pause.start();
        assert_eq!(wait(&pause), SMOOTH_TOKENS);
    }

    #[test]
    fn a_slow_token_starts_the_count_again() {
        let pause = Pause::default();
        pause.start();
        for _ in 1..SMOOTH_TOKENS {
            assert!(!pause.waited(QUICK));
        }
        assert!(!pause.waited(SLOW));
        assert_eq!(wait(&pause), SMOOTH_TOKENS);
    }

    #[test]
    fn repeated_stalls_rest_longer_until_forgiven() {
        let pause = Pause::default();
        for k in 0..DOUBLINGS + 3 {
            pause.start();
            assert_eq!(wait(&pause), SMOOTH_TOKENS << k.min(DOUBLINGS));
        }
        for _ in 0..CALM {
            pause.relayed();
        }
        pause.start();
        assert_eq!(wait(&pause), SMOOTH_TOKENS);
    }

    #[test]
    fn an_expensive_stall_rests_longer() {
        let pause = Pause::default();
        pause.start();
        pause.cost(100);
        assert_eq!(wait(&pause), SMOOTH_TOKENS);
        pause.start();
        pause.cost(REREAD_SHARE * 5000);
        assert_eq!(wait(&pause), 5000);
    }
}
