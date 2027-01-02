//! `with_experts_stream` và lệnh đọc sớm khi phiên có `EarlyReads`.

use super::*;
use crate::cache::LazySlots;

/// Đọc trước expert sắp dùng.
pub trait ReadEarly {
    /// Phiên có đọc sớm được không. Không thì `read_early` không làm gì.
    fn reads_early(&self) -> bool;

    /// Bắt đầu đọc các expert `now` (dùng ngay sau đây) rồi `soon` (đoán là sắp dùng), bỏ qua expert đã có trong
    /// RAM. Không đợi, không đổi cache.
    fn read_early(&mut self, now: &[ExpertKey], soon: &[ExpertKey]);
}

impl ReadEarly for Session {
    fn reads_early(&self) -> bool {
        self.early.is_some()
    }

    fn read_early(&mut self, now: &[ExpertKey], soon: &[ExpertKey]) {
        let (Some(early), Some(catalog)) = (&mut self.early, &self.catalog) else {
            return;
        };
        let away = |keys: &[ExpertKey]| -> Vec<ExpertKey> {
            let keys = keys.iter().copied();
            keys.filter(|key| !self.expert_cache.contains(*key))
                .collect()
        };
        early.fetch(catalog, &away(now), &away(soon));
    }
}

/// Phần đọc của một `ExpertStream`: expert trượt thứ `m` có khoá `keys[m]`.
#[derive(Clone)]
pub(super) struct Pending<'a> {
    pub early: &'a EarlyReads,
    pub keys: Vec<ExpertKey>,
}

/// Như `with_experts_stream`, expert trượt do `EarlyReads` đọc.
pub(super) fn stream<R>(
    session: &mut Session,
    keys: &[ExpertKey],
    f: impl FnOnce(&ExpertStream<'_>) -> Result<R, SessionError>,
) -> Result<R, SessionError> {
    let (Some(early), Some(catalog)) = (&mut session.early, &session.catalog) else {
        return Err(SessionError::ExpertLayout(
            llmk_env::tr!(
                "phiên không có luồng đọc expert",
                "session has no expert reader thread"
            )
            .into(),
        ));
    };
    let cache = &mut session.expert_cache;
    let len = catalog.slot_bytes();
    let mut batch = cache.reserve_batch(keys, len)?;
    let mut missed = Vec::with_capacity(batch.bufs.len());
    for (key, data) in std::mem::take(&mut batch.bufs) {
        early.need(catalog, key, data);
        missed.push(key);
    }
    let mut miss_of = vec![None; keys.len()];
    for (m, &pos) in batch.miss_at.iter().enumerate() {
        miss_of[pos] = Some(m);
    }
    let cells: Vec<OnceLock<Vec<u8>>> = missed.iter().map(|_| OnceLock::new()).collect();
    let mut order: Vec<usize> = (0..keys.len()).filter(|&i| miss_of[i].is_none()).collect();
    order.extend(&batch.miss_at);
    let slots = batch.slots.iter().zip(&miss_of);
    let direct = slots
        .map(|(&slot, miss)| match miss {
            None => cache.blob(slot).map(Held::Slot),
            Some(_) => None,
        })
        .collect();
    let waited = AtomicU64::new(0);
    let stream = ExpertStream {
        direct,
        miss: miss_of,
        cells: &cells,
        order,
        sync: &READY,
        pending: Some((
            Pending {
                early,
                keys: missed.clone(),
            },
            &waited,
        )),
        late: None,
    };
    let result = f(&stream);
    // Expert đã xếp mà `f` chưa lấy (lỗi giữa chừng) vẫn phải vào cache.
    let rest = (0..missed.len()).try_for_each(|m| stream.arrive(m).map(drop));
    drop(stream);
    cache.add_io_ns(waited.into_inner());
    let filled = missed.into_iter().zip(cells);
    let filled = filled.filter_map(|(key, cell)| Some((key, cell.into_inner()?)));
    let held = match cache.commit_batch(batch, filled.collect(), len) {
        Ok(held) => held,
        Err(err) => return result.and(rest).and(Err(err.into())),
    };
    let mut freed = Ok(());
    for slot in held {
        freed = freed.and(cache.release(slot).map_err(SessionError::from));
    }
    result.and_then(|out| freed.map(|()| out))
}
