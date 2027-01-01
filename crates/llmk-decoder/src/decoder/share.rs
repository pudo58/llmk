//! Nhường máy: theo dõi ứng dụng khác thiếu bao nhiêu VRAM, máy còn bao nhiêu RAM, và quyết định nhường
//! hay lấy lại.

use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use llmk_core::{ExpertKey, VramDemand, VramRivals, memory_status, process_name};

use super::{DecoderError, DecoderRuntime, GreedyDecoder};

mod ram;
pub(crate) use ram::GiveRam;
use ram::RamPolicy;

/// Số đo gần nhất của luồng theo dõi.
#[derive(Clone, Copy, Default)]
struct News {
    count: u64,
    demand: VramDemand,
    /// RAM còn trống của máy.
    free_ram: u64,
}

pub(crate) struct Share {
    news: Arc<Mutex<News>>,
    seen: u64,
    /// Tổng VRAM của card.
    total: u64,
    /// Byte llmk giữ trên card ở lần xem trước.
    held: u64,
    policy: Policy,
    ram: RamPolicy,
    /// Expert đã gỡ để nhường chỗ, từ nguội tới nóng.
    refill: Vec<ExpertKey>,
    /// Đã được lấy lại chỗ: chép dần `refill` lên card.
    back: bool,
}

impl Share {
    /// Số đo chưa xem.
    fn news(&mut self) -> Option<News> {
        let news = self.news.lock().unwrap_or_else(|e| e.into_inner());
        if news.count == self.seen {
            return None;
        }
        self.seen = news.count;
        Some(*news)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Step {
    Keep,
    Give(u64),
    Regain(u64),
}

#[derive(Default)]
struct Policy {
    lent: bool,
    /// Số lần đo liên tiếp không ai thiếu.
    calm: u32,
    /// Số lần đo bỏ qua sau khi vừa nhường, đợi bộ đếm theo kịp.
    skip: u32,
}

impl Policy {
    /// `held` là số byte chắc chắn llmk đang giữ trên card lúc đo.
    fn next(&mut self, seen: &VramDemand, held: u64, total: u64) -> Step {
        const MARGIN: u64 = 256 << 20;
        const LEAST: u64 = 64 << 20;
        const CALM: u32 = 10;
        if self.skip > 0 {
            self.skip -= 1;
            return Step::Keep;
        }
        let room = VramDemand::room(seen.used, total);
        // Windows cũng có thể đẩy chính llmk ra.
        let own = held.saturating_sub(seen.mine);
        let short = seen.starved + if own >= LEAST { own } else { 0 };
        if short > 0 {
            self.calm = 0;
            // Phần đã nhường mà ứng dụng kia chưa lấy thì không nhường thêm lần nữa.
            let give = (short + MARGIN).saturating_sub(room);
            if give < LEAST {
                return Step::Keep;
            }
            self.lent = true;
            self.skip = 1;
            return Step::Give(give);
        }
        if !self.lent {
            return Step::Keep;
        }
        self.calm += 1;
        if self.calm < CALM || room < 2 * MARGIN {
            return Step::Keep;
        }
        self.calm = 0;
        Step::Regain(room - MARGIN)
    }
}

fn watch(luid: [u8; 8], total: u64, news: &Weak<Mutex<News>>) {
    const EVERY: Duration = Duration::from_millis(500);
    let Some(mut rivals) = VramRivals::open(luid, total) else {
        return;
    };
    while let Some(news) = news.upgrade() {
        if let Some(demand) = rivals.read() {
            let mut news = news.lock().unwrap_or_else(|e| e.into_inner());
            news.demand = demand;
            news.free_ram = memory_status().map_or(u64::MAX, |ram| ram.available_bytes);
            news.count += 1;
        }
        drop(news);
        std::thread::sleep(EVERY);
    }
}

impl DecoderRuntime {
    /// Bắt đầu nhường VRAM cho ứng dụng khác. Trả `false` khi máy không đo được: chạy CPU, không phải
    /// Windows, hoặc `LLMK_SHARE=0`.
    pub(crate) fn share_machine(&mut self) -> bool {
        if !llmk_env::SHARE.on() || llmk_env::DETERMINISTIC.on() {
            return false;
        }
        let id = self
            .gpu
            .as_mut()
            .and_then(|g| g.install(crate::gpu::card_id));
        let Some((luid, total)) = id else {
            return false;
        };
        let news = Arc::new(Mutex::new(News::default()));
        let mine = Arc::downgrade(&news);
        let started = std::thread::Builder::new()
            .name("llmk-share".into())
            .spawn(move || watch(luid, total, &mine));
        self.share = started.is_ok().then(|| Share {
            news,
            seen: 0,
            total,
            held: 0,
            policy: Policy::default(),
            ram: RamPolicy::default(),
            refill: Vec::new(),
            back: false,
        });
        self.share.is_some()
    }

    pub(crate) fn shares(&self) -> bool {
        self.share.is_some()
    }

    /// Đang trả lại nhiều chỗ, như lúc có game. Vài trăm MB cho cửa sổ của ứng dụng khác thì không tính.
    pub(crate) fn lending(&self) -> bool {
        /// Khoảng 0,9 GB.
        const MANY: usize = 512;
        self.share
            .as_ref()
            .is_some_and(|share| share.policy.lent && share.refill.len() >= MANY)
            || self.load.as_ref().is_some_and(|load| load.giving())
    }
}

/// Nhường máy giữa hai token, hai lô prefill, và lúc rảnh.
pub(crate) trait MakeWay {
    /// Nhường hoặc lấy lại theo số đo mới nhất. Chưa có số đo mới thì gần như không tốn gì. Trả RAM xong thì
    /// một phần RAM không còn ghim: `finish_load` ghim lại khi đã lấy lại và nạp đủ.
    fn make_way(&mut self) -> Result<(), DecoderError>;

    fn share_vram(&mut self, seen: &VramDemand) -> Result<(), DecoderError>;

    /// Chép lại lên card một phần các expert đã gỡ, nóng nhất trước. Xong hoặc hết chỗ thì thôi.
    fn take_back(&mut self) -> Result<(), DecoderError>;
}

impl MakeWay for GreedyDecoder {
    fn make_way(&mut self) -> Result<(), DecoderError> {
        self.settle_out()?;
        let Some(share) = &mut self.runtime.share else {
            return Ok(());
        };
        let Some(news) = share.news() else {
            if !share.refill.is_empty() {
                self.take_back()?;
            }
            return Ok(());
        };
        self.share_vram(&news.demand)?;
        self.share_ram(news.free_ram)
    }

    fn share_vram(&mut self, seen: &VramDemand) -> Result<(), DecoderError> {
        let (Some(share), Some(gpu)) = (&mut self.runtime.share, &mut self.runtime.gpu) else {
            return Ok(());
        };
        let held = gpu.install(crate::gpu::held_vram);
        // Số đo chụp ở đâu đó từ lần xem trước tới giờ: lấy mức thấp hơn thì vùng vừa cấp không bị coi
        // là đang bị đẩy ra.
        let sure = held.min(std::mem::replace(&mut share.held, held));
        match share.policy.next(seen, sure, share.total) {
            Step::Keep => {}
            Step::Give(bytes) => {
                let (given, gone) = gpu.install(|| crate::gpu::give_vram(bytes))?;
                share.refill.splice(0..0, gone);
                if given > 0 {
                    let who = process_name(seen.who).unwrap_or_else(|| {
                        llmk_env::tr!("ứng dụng khác", "another application").into()
                    });
                    let gib = given as f64 / (1u64 << 30) as f64;
                    llmk_env::say!(
                        "llmk: nhường {gib:.1} GB VRAM cho {who}",
                        "llmk: giving {gib:.1} GB of VRAM to {who}"
                    );
                }
            }
            Step::Regain(bytes) => {
                share.back = true;
                if gpu.install(|| crate::gpu::regain_vram(bytes)) {
                    share.policy.lent = false;
                    llmk_env::say!("llmk: đã lấy lại đủ VRAM", "llmk: took back enough VRAM");
                }
            }
        }
        Ok(())
    }

    fn take_back(&mut self) -> Result<(), DecoderError> {
        /// Khoảng 110 MB, chép mất cỡ một token.
        const BATCH: usize = 64;
        let Some(share) = self.runtime.share.as_mut().filter(|share| share.back) else {
            return Ok(());
        };
        let mut left = std::mem::take(&mut share.refill);
        let room = self.run(|model, _| {
            let room = crate::gpu::expert_free_slots(1);
            let batch = left.split_off(left.len() - left.len().min(BATCH).min(room));
            if let Some(exp) = &model.exp {
                crate::exp::warm_experts(exp, &mut model.session, &batch)
                    .map_err(|err| DecoderError::Layout(err.to_string()))?;
            }
            Ok(room)
        })?;
        if let Some(share) = &mut self.runtime.share {
            // Hết chỗ mà chưa hết danh sách thì đợi lần lấy lại kế.
            share.back = room > BATCH;
            share.refill = left;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mib(m: u64) -> u64 {
        m << 20
    }

    fn seen(used: u64, starved: u64) -> VramDemand {
        VramDemand {
            used: mib(used),
            starved: mib(starved),
            ..VramDemand::default()
        }
    }

    #[test]
    fn gives_what_is_missing_then_waits() {
        let mut policy = Policy::default();
        let total = mib(8188);
        assert_eq!(policy.next(&seen(7719, 0), 0, total), Step::Keep);
        // Số đo thật khi một tiến trình thiếu 2.304 MiB.
        assert_eq!(
            policy.next(&seen(7719, 2304), 0, total),
            Step::Give(mib(2560))
        );
        assert_eq!(policy.next(&seen(7719, 2304), 0, total), Step::Keep);
        // Đã nhường mà bên kia chưa lấy: không nhường thêm.
        assert_eq!(policy.next(&seen(5159, 2304), 0, total), Step::Keep);
        // Bên kia xin thêm thì nhường tiếp phần còn thiếu.
        assert_eq!(
            policy.next(&seen(7460, 1000), 0, total),
            Step::Give(mib(1040))
        );
    }

    #[test]
    fn regains_only_after_a_calm_spell() {
        let mut policy = Policy::default();
        let total = mib(8188);
        policy.next(&seen(7719, 2304), 0, total);
        policy.next(&seen(7719, 0), 0, total);
        // Ứng dụng kia đang dùng hết phần được nhường.
        for _ in 0..30 {
            assert_eq!(policy.next(&seen(7400, 0), 0, total), Step::Keep);
        }
        let mut policy = Policy {
            lent: true,
            ..Policy::default()
        };
        for _ in 0..9 {
            assert_eq!(policy.next(&seen(5000, 0), 0, total), Step::Keep);
        }
        assert_eq!(
            policy.next(&seen(5000, 0), 0, total),
            Step::Regain(mib(2420))
        );
        // Chưa nhường gì thì không có gì để lấy lại.
        let mut idle = Policy::default();
        for _ in 0..30 {
            assert_eq!(idle.next(&seen(1000, 0), 0, total), Step::Keep);
        }
    }

    #[test]
    fn gives_when_llmk_itself_is_pushed_out() {
        let mut policy = Policy::default();
        let total = mib(8188);
        let seen = VramDemand {
            mine: mib(4434),
            ..seen(7719, 0)
        };
        assert_eq!(policy.next(&seen, mib(4480), total), Step::Keep);
        assert_eq!(policy.next(&seen, mib(6434), total), Step::Give(mib(2256)));
    }
}
