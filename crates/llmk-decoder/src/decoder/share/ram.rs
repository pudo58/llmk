//! Nhường RAM khi máy sắp hết. Trả trước là expert card đang giữ: bản trên card ở lại làm bản duy nhất
//! (`gpu/rt/sole.rs`), nên lượt sau không phải đọc đĩa. Phần đã trả giữ nguyên cỡ tới khi máy dư RAM: expert
//! nào bị đọc lại thì lượt `settle_out` kế trả phần thừa.

use llmk_consts::decoder::decode::{RAM_DIRE, RAM_LOW};
use llmk_consts::decoder::gpu::rt::PIN_SHARED_MIN_FREE;
use llmk_core::{ExpertLoad, GivePlan, ShareRam};

use super::{DecoderError, ExpertKey, GreedyDecoder, Step};

/// Ít hơn `RAM_LOW` thì Windows bắt đầu đẩy ứng dụng ra đĩa.
#[derive(Default)]
pub(super) struct RamPolicy {
    calm: u32,
    /// Số byte expert phải nằm ngoài RAM, 0 khi không nhường.
    out: u64,
}

impl RamPolicy {
    /// `free` là RAM trống của máy. `gone` là số byte expert không nằm trong RAM khi đang nhường, `None`
    /// khi không nhường.
    pub(super) fn next(&mut self, free: u64, gone: Option<u64>) -> Step {
        /// Hụt chút ít thì trả vừa đủ: expert không còn trong RAM thì chậm hơn.
        const GOAL: u64 = RAM_LOW + (768 << 20);
        const DIRE_GOAL: u64 = 4 << 30;
        /// Lấy lại xong vẫn phải còn chừng này.
        const SPARE: u64 = 3 << 30;
        const CALM: u32 = 20;
        if free < RAM_LOW {
            self.calm = 0;
            let goal = if free < RAM_DIRE { DIRE_GOAL } else { GOAL };
            return Step::Give(goal - free);
        }
        match gone {
            Some(gone) if free >= gone + SPARE => self.calm += 1,
            _ => self.calm = 0,
        }
        if self.calm < CALM {
            return Step::Keep;
        }
        self.calm = 0;
        Step::Regain(gone.unwrap_or(0))
    }

    /// Số byte expert đã vào lại RAM so với mức đang nhường, 0 khi chưa đáng dọn.
    fn crept(&self, left: u64) -> u64 {
        const SLACK: u64 = 256 << 20;
        let crept = self.out.saturating_sub(left);
        if crept > SLACK { crept } else { 0 }
    }
}

/// Trả RAM của expert và giữ mức đã trả.
pub(crate) trait GiveRam {
    fn share_ram(&mut self, free: u64) -> Result<(), DecoderError>;

    /// Lượt đọc prompt vừa rồi đưa expert vào lại RAM thì trả phần đó.
    fn settle_out(&mut self) -> Result<(), DecoderError>;

    /// Trả `bytes` byte expert, bỏ ghim vừa đủ. Trả số byte trả được.
    fn give_ram(&mut self, bytes: u64) -> Result<u64, DecoderError>;
}

impl GiveRam for GreedyDecoder {
    fn share_ram(&mut self, free: u64) -> Result<(), DecoderError> {
        // Cuộc chat cũ trả được ngay, nên bỏ trước expert, trừ cuộc phải đọc lại quá lâu.
        if free < RAM_LOW && self.shelf.clear(free < RAM_DIRE) > 0 {
            return Ok(());
        }
        let runtime = &mut self.runtime;
        let (Some(share), Some(gpu), Some(load)) =
            (&mut runtime.share, &mut runtime.gpu, &mut runtime.load)
        else {
            return Ok(());
        };
        let gone = load.giving().then(|| load.left());
        // Đang nạp lần đầu, hoặc đang nạp lại: xong đã.
        if gone.is_none() && load.left() > 0 {
            return Ok(());
        }
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        match share.ram.next(free, gone) {
            Step::Keep => {}
            Step::Give(bytes) => {
                let given = self.give_ram(bytes)?;
                if given > 0 {
                    llmk_env::say!(
                        "llmk: trả {:.1} GB RAM, máy chỉ còn {:.1} GB trống",
                        "llmk: giving back {:.1} GB of RAM, the machine has only {:.1} GB free",
                        gib(given),
                        gib(free)
                    );
                }
            }
            Step::Regain(bytes) => {
                share.ram.out = 0;
                gpu.install(crate::gpu::forget_sole);
                load.take_back();
                runtime.settled = false;
                llmk_env::say!(
                    "llmk: nạp lại {:.1} GB expert vào RAM",
                    "llmk: loading {:.1} GB of experts back into RAM",
                    gib(bytes)
                );
            }
        }
        Ok(())
    }

    fn settle_out(&mut self) -> Result<(), DecoderError> {
        let (Some(share), Some(load)) = (&self.runtime.share, &self.runtime.load) else {
            return Ok(());
        };
        let crept = share.ram.crept(load.left());
        if crept > 0 {
            self.give_ram(crept)?;
        }
        Ok(())
    }

    fn give_ram(&mut self, bytes: u64) -> Result<u64, DecoderError> {
        let runtime = &mut self.runtime;
        let (Some(share), Some(gpu), Some(load)) =
            (&mut runtime.share, &mut runtime.gpu, &mut runtime.load)
        else {
            return Ok(0);
        };
        let session = &mut self.model.session;
        let cached = gpu.install(crate::gpu::cached_by_heat)?;
        let held = cached.len();
        let mut first = cached;
        first.retain(|key| session.in_ram(*key));
        let sole = held - first.len();
        // Phần còn lại của cache card để expert đang cần ra vào.
        let most = (held * 3 / 4).saturating_sub(sole).min(first.len());
        // Chưa ghim thì coi như mọi lớp đã ghim: expert trả đi dồn vào các lớp cuối, các lớp còn đủ ghim được
        // ngay sau đó.
        let mut pins = gpu.install(crate::gpu::pinned_spans);
        let fresh = !runtime.settled && !load.giving() && pins.is_empty();
        if fresh {
            pins = spans(&session.preloaded_experts());
        }
        let given = loop {
            let given = pick(load, session, &first, most, bytes, &pins);
            let short = given.bytes < bytes || given.cold() && given.twins.len() < most;
            // Bỏ ghim thêm một vùng thì có thêm expert card đang giữ để trả.
            if !short || pins.is_empty() {
                break given;
            }
            if fresh {
                pins.pop();
            } else {
                if !gpu.install(crate::gpu::loosen_ram)? {
                    break given;
                }
                pins = gpu.install(crate::gpu::pinned_spans);
            }
        };
        let twins = given.twins.clone();
        // SAFETY: `cached_by_heat` vừa đợi card xong mọi lệnh chép, và `pick` bỏ qua mọi vùng còn ghim.
        let bytes = unsafe { load.give(session, given)? };
        gpu.install(|| crate::gpu::keep_sole(&twins));
        share.ram.out = load.left();
        if fresh {
            gpu.pin_ram(session, 0, PIN_SHARED_MIN_FREE)
                .map_err(DecoderError::Layout)?;
            runtime.settled = true;
        }
        Ok(bytes)
    }
}

/// Gom các vùng liền nhau: (địa chỉ, số byte), theo thứ tự lớp.
fn spans(blobs: &[&[u8]]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for blob in blobs {
        let at = blob.as_ptr() as usize;
        match out.last_mut() {
            Some((start, len)) if *start + *len == at => *len += blob.len(),
            _ => out.push((at, blob.len())),
        }
    }
    out
}

/// Chọn expert để trả, trừ expert nằm trong `pins`.
fn pick(
    load: &ExpertLoad,
    session: &llmk_core::Session,
    first: &[ExpertKey],
    most: usize,
    bytes: u64,
    pins: &[(usize, usize)],
) -> llmk_core::Given {
    let loose = |at: usize, len: usize| {
        let hit = |&(start, size): &(usize, usize)| start < at + len && at < start + size;
        !pins.iter().any(hit)
    };
    let plan = GivePlan {
        first,
        most,
        bytes,
        loose: &loose,
    };
    load.pick(session, &plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mib(m: u64) -> u64 {
        m << 20
    }

    #[test]
    fn ram_is_given_when_low_and_regained_when_it_fits() {
        let mut ram = RamPolicy::default();
        assert_eq!(ram.next(mib(5000), None), Step::Keep);
        assert_eq!(ram.next(mib(1000), None), Step::Give(mib(1304)));
        assert_eq!(ram.next(mib(700), None), Step::Give(mib(3396)));
        // Đủ chỗ cho phần đã trả cộng 3 GB, và yên 20 lần đo.
        let gone = Some(mib(4000));
        for _ in 0..40 {
            assert_eq!(ram.next(mib(7000), gone), Step::Keep);
        }
        for _ in 0..19 {
            assert_eq!(ram.next(mib(7100), gone), Step::Keep);
        }
        assert_eq!(ram.next(mib(7100), gone), Step::Regain(mib(4000)));
        // Không nhường thì không có gì để lấy lại, dù RAM trống nhiều.
        for _ in 0..40 {
            assert_eq!(ram.next(mib(20_000), None), Step::Keep);
        }
    }

    #[test]
    fn only_a_real_creep_is_given_again() {
        let ram = RamPolicy {
            out: mib(1000),
            ..RamPolicy::default()
        };
        assert_eq!(ram.crept(mib(900)), 0);
        assert_eq!(ram.crept(mib(1200)), 0);
        assert_eq!(ram.crept(mib(600)), mib(400));
        assert_eq!(RamPolicy::default().crept(0), 0);
    }
}
