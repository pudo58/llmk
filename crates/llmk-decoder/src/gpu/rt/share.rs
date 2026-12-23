//! Nhường VRAM cho ứng dụng khác khi đang chạy, và lấy lại sau đó.

use super::*;

/// Sức chứa trước lần nhường đầu tiên.
#[derive(Clone, Copy)]
pub(super) struct Lent {
    cap: usize,
    decode_cap: usize,
    /// Byte llmk giữ trên card lúc đó.
    held: usize,
}

pub(super) trait ShareVram {
    /// Gỡ expert cũ nhất tới khi trả được `bytes` byte cho driver, rồi giữ cache expert ở mức đó
    /// (`Ledger::share`). Chừa lại ít nhất `KEEP` expert. Trả số byte đã nhường và các expert
    /// bị gỡ, từ nguội tới nóng. Gọi giữa hai token hoặc hai lô prefill.
    fn give_vram(&mut self, bytes: usize) -> Result<(usize, Vec<ExpertKey>), GpuError>;

    /// Cho llmk dùng thêm `bytes` byte. Đủ như trước khi nhường thì thôi nhường; trả `true` khi đó.
    fn regain_vram(&mut self, bytes: usize) -> bool;

    /// Đang nhường mà sắp đọc prompt dài: lấy lại đủ chỗ cho `work` byte vùng tạm và `WORK` expert, đọc
    /// xong thì `make_way` nhường lại. Không có chỗ này thì cả lô tính trên CPU, chậm hơn hàng chục
    /// lần, tức là giành CPU lâu hơn nhiều so với giành card vài giây.
    fn borrow(&mut self, work: usize);

    fn set_caps(&mut self, cap: usize, decode_cap: usize);
}

impl ShareVram for Runtime {
    fn give_vram(&mut self, bytes: usize) -> Result<(usize, Vec<ExpertKey>), GpuError> {
        const KEEP: usize = 64;
        self.ensure_healthy()?;
        // Ngân sách cố định của chế độ tất định không đổi theo máy.
        if self.dev.mem.fixed != 0 || self.experts.len() <= KEEP {
            return Ok((0, Vec::new()));
        }
        let held = self.dev.mem.charged;
        let lent = *self.lent.get_or_insert(Lent {
            cap: self.cap.max(self.prefill_cap),
            decode_cap: self.decode_cap,
            held,
        });
        let goal = held.saturating_sub(bytes);
        let mut gone: Vec<(u64, ExpertKey)> =
            self.experts.iter().map(|(k, s)| (s.last, *k)).collect();
        while self.dev.mem.charged > goal && self.experts.len() > KEEP {
            if !self.evict_vram()? {
                break;
            }
        }
        self.dev.mem.share = goal.max(1);
        let places = self.expert_places().max(1);
        self.set_caps(lent.cap.min(places), lent.decode_cap.min(places));
        self.full = true;
        gone.retain(|(_, key)| !self.experts.contains_key(key));
        gone.sort_unstable();
        let gone = gone.into_iter().map(|(_, key)| key).collect();
        Ok((held.saturating_sub(self.dev.mem.charged), gone))
    }

    fn regain_vram(&mut self, bytes: usize) -> bool {
        let Some(lent) = self.lent else {
            return true;
        };
        let room = self.dev.mem.charged.saturating_add(bytes);
        self.full = false;
        if room >= lent.held {
            self.lent = None;
            self.dev.mem.share = 0;
            self.set_caps(lent.cap, lent.decode_cap);
            return true;
        }
        self.dev.mem.share = room;
        let stride = self.arena.as_ref().map_or(0, |arena| arena.stride);
        let places = self.expert_places() + bytes.checked_div(stride).unwrap_or(0);
        self.set_caps(lent.cap.min(places), lent.decode_cap.min(places));
        false
    }

    fn borrow(&mut self, work: usize) {
        const WORK: usize = 512;
        let Some(lent) = self.lent else {
            return;
        };
        let stride = self.arena.as_ref().map_or(0, |arena| arena.stride);
        let places = self.expert_places();
        let rest = self.dev.mem.charged.saturating_sub(places * stride);
        let floor = rest.saturating_add(work).saturating_add(WORK * stride);
        if places < WORK && self.dev.mem.share < floor {
            self.dev.mem.share = floor;
            self.set_caps(lent.cap.min(WORK), lent.decode_cap.min(WORK));
            self.full = false;
        }
    }

    /// `settle_decode` có thể đang hạ `cap` xuống `decode_cap`: giữ nguyên trạng thái đó.
    fn set_caps(&mut self, cap: usize, decode_cap: usize) {
        self.decode_cap = decode_cap.min(cap);
        if self.prefill_cap == 0 {
            self.cap = cap;
        } else {
            self.prefill_cap = cap;
            self.cap = self.decode_cap;
        }
    }
}

/// Mã card theo Windows và tổng VRAM.
pub(crate) fn card_id() -> Option<([u8; 8], u64)> {
    let slot = access();
    let rt = slot.as_ref()?;
    Some((super::super::drv::luid(&rt.dev)?, rt.dev.mem_info().ok()?.1))
}

/// Byte llmk đang giữ trên card, theo sổ cấp phát.
pub(crate) fn held_vram() -> u64 {
    access().as_ref().map_or(0, |rt| rt.dev.mem.bytes as u64)
}

/// Xem `ShareVram::give_vram`.
pub(crate) fn give_vram(bytes: u64) -> Result<(u64, Vec<ExpertKey>), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok((0, Vec::new()));
    };
    let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
    let (given, gone) = rt
        .give_vram(bytes)
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok((given as u64, gone))
}

/// Buông RAM của expert: đợi card xong mọi lệnh chép rồi bỏ ghim. Trả các expert card đang giữ, nóng nhất
/// trước: bản trong RAM của chúng chưa cần tới.
pub(crate) fn release_ram() -> Result<Vec<ExpertKey>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(Vec::new());
    };
    rt.dev
        .drain()
        .inspect_err(|_| rt.broken = true)
        .map_err(|err| GemvError::Device(err.msg))?;
    rt.dev.unpin_hosts();
    let mut held: Vec<(u64, ExpertKey)> = rt.experts.iter().map(|(k, s)| (s.last, *k)).collect();
    held.sort_unstable_by(|a, b| b.cmp(a));
    Ok(held.into_iter().map(|(_, key)| key).collect())
}

/// Xem `ShareVram::regain_vram`.
pub(crate) fn regain_vram(bytes: u64) -> bool {
    let mut slot = access();
    let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
    slot.as_mut().is_none_or(|rt| rt.regain_vram(bytes))
}
