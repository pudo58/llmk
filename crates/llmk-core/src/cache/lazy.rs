//! Chỗ cố định trong RAM cho mọi expert ở chế độ preload, được nạp dần.
//!
//! Mỗi lớp là một khối RAM liền: expert theo ID, mỗi expert là gate, up, down nối nhau, expert đầu ở
//! đầu trang để ghim được từng đoạn (`LLMK_GPU_PIN_RAM`). Khối này không đọc file: luồng đọc của
//! `ExpertLoad` xin việc bằng `take`, ghi byte vào `piece` rồi trả việc bằng `done`.
//!
//! Hai loại việc. Việc gấp là từng phần của expert đang có người đợi. Việc nền là cụm
//! expert kề nhau, làm lần lượt qua các lớp khi không còn việc gấp nào.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use llmk_consts::engine::io::{LOAD_FAR_SPARSE, LOAD_GROUP, LOAD_GROUP_SPARSE};

use super::{CacheError, ExpertKey};

mod give;
pub(crate) use give::span;

/// Phần gate, up, down của một lớp trong file.
#[derive(Clone, Debug)]
pub(crate) struct LayerSource {
    pub layer: u32,
    /// (offset file của expert 0, byte mỗi expert).
    pub parts: Vec<(u64, usize)>,
}

/// Vùng RAM ban đầu toàn 0, ghi qua con trỏ thô. Hệ điều hành chỉ cấp trang khi có người ghi.
struct Block {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

// SAFETY: `Block` chỉ là địa chỉ; `LazyExperts` bảo đảm mỗi byte có tối đa một luồng ghi, và chỉ đọc
// sau khi luồng đó đã báo xong.
unsafe impl Send for Block {}
// SAFETY: như trên.
unsafe impl Sync for Block {}

impl Block {
    fn new(bytes: usize) -> Result<Self, CacheError> {
        const PAGE: usize = 4096;
        let no_ram =
            || CacheError::Io(llmk_env::tr!("hết RAM cho expert", "out of RAM for experts").into());
        let layout =
            std::alloc::Layout::from_size_align(bytes.max(1), PAGE).map_err(|_| no_ram())?;
        // SAFETY: `layout` khác 0 byte.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(no_ram());
        }
        Ok(Self { ptr, layout })
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: `ptr` do `alloc_zeroed` cấp với đúng `layout`.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

struct LayerPlace {
    source: LayerSource,
    block: Block,
    /// Byte mỗi expert.
    len: usize,
}

/// Việc cho một luồng đọc. Expert đánh số `lớp * experts + ID`, lớp theo thứ tự trong file.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LoadJob {
    /// Một phần của một expert đang có người đợi.
    Near { expert: usize, part: usize },
    /// Vài expert của một lớp, ID tăng dần.
    Far(Vec<usize>),
}

/// Sổ việc, luôn dùng dưới khoá.
struct Desk {
    /// Số phần còn phải đọc của expert đã có người nhận; `None` khi chưa ai nhận.
    parts_left: Vec<Option<usize>>,
    near: VecDeque<(usize, usize)>,
    /// Số việc gấp và số việc nền đang có luồng làm.
    near_busy: usize,
    far_busy: usize,
    /// Việc nền tìm từ lớp này trở đi rồi vòng lại.
    front: usize,
    /// Các lớp có người cần gần hết: việc nền đang tới đó, nên người đợi không xếp việc gấp.
    dense: Range<usize>,
    /// Đang có người đợi expert lẻ: việc nền chia nhỏ để không giữ ổ đĩa lâu.
    sparse: bool,
    /// ID đầu của cụm nền kế ở mỗi lớp.
    next: Vec<usize>,
    /// Số expert chưa vào RAM của mỗi lớp.
    layer_left: Vec<usize>,
    failed: Option<String>,
    stop: bool,
    /// Đang nhường RAM (`forget`): luồng đọc chỉ làm việc gấp.
    hold: bool,
}

pub(crate) struct LazyExperts {
    layers: Vec<LayerPlace>,
    experts: usize,
    ready: Vec<AtomicBool>,
    desk: Mutex<Desk>,
    /// Có expert vừa vào RAM, hoặc lượt nạp hỏng.
    arrived: Condvar,
    /// Có việc mới cho luồng đọc.
    work: Condvar,
    /// Số byte chưa vào RAM.
    left: AtomicU64,
    /// Lúc expert cuối cùng vào RAM.
    finished: OnceLock<Instant>,
}

impl std::fmt::Debug for LazyExperts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        llmk_env::put!(
            f,
            "LazyExperts({} lớp)",
            "LazyExperts({} layers)",
            self.layers.len()
        )
    }
}

impl LazyExperts {
    pub(crate) fn new(sources: Vec<LayerSource>, experts: usize) -> Result<Self, CacheError> {
        let mut layers = Vec::with_capacity(sources.len());
        let mut left = 0u64;
        for source in sources {
            let len: usize = source.parts.iter().map(|part| part.1).sum();
            let bytes = len.checked_mul(experts).ok_or(CacheError::Overflow)?;
            left += bytes as u64;
            layers.push(LayerPlace {
                source,
                block: Block::new(bytes)?,
                len,
            });
        }
        let total = layers.len() * experts;
        Ok(Self {
            experts,
            ready: (0..total).map(|_| AtomicBool::new(false)).collect(),
            desk: Mutex::new(Desk {
                parts_left: vec![None; total],
                near: VecDeque::new(),
                near_busy: 0,
                far_busy: 0,
                front: 0,
                dense: 0..0,
                sparse: false,
                next: vec![0; layers.len()],
                layer_left: vec![experts; layers.len()],
                failed: None,
                stop: false,
                hold: false,
            }),
            arrived: Condvar::new(),
            work: Condvar::new(),
            left: AtomicU64::new(left),
            finished: OnceLock::new(),
            layers,
        })
    }

    fn desk(&self) -> MutexGuard<'_, Desk> {
        self.desk.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Khoá và số thứ tự của mọi expert, lớp theo thứ tự trong file.
    pub(crate) fn keys(&self) -> impl Iterator<Item = (usize, ExpertKey)> + '_ {
        self.layers.iter().enumerate().flat_map(move |(at, place)| {
            (0..self.experts).map(move |id| {
                let key = ExpertKey {
                    layer: place.source.layer,
                    expert: id as u32,
                };
                (at * self.experts + id, key)
            })
        })
    }

    /// Số byte expert chưa vào RAM.
    pub(crate) fn left(&self) -> u64 {
        self.left.load(Ordering::Relaxed)
    }

    /// Lúc expert cuối cùng vào RAM, `None` khi còn đang nạp.
    pub(crate) fn finished(&self) -> Option<Instant> {
        self.finished.get().copied()
    }

    /// Lớp chứa `expert` đã vào RAM đủ.
    pub(crate) fn layer_full(&self, expert: usize) -> bool {
        self.desk().layer_left[expert / self.experts] == 0
    }

    fn place(&self, expert: usize) -> (&LayerPlace, usize) {
        let place = &self.layers[expert / self.experts];
        (place, expert % self.experts * place.len)
    }

    /// Chỗ của phần `part`: (offset trong file, vùng đích).
    ///
    /// # Safety
    /// Chỉ luồng đang giữ việc chứa phần này được gọi, mỗi phần một lần, và phải thả vùng đích trước
    /// khi gọi `done`.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn piece(&self, expert: usize, part: usize) -> (u64, &mut [u8]) {
        let (place, start) = self.place(expert);
        let before: usize = place.source.parts[..part].iter().map(|p| p.1).sum();
        let (base, slice) = place.source.parts[part];
        let offset = base + (expert % self.experts) as u64 * slice as u64;
        // SAFETY: phần nằm trọn trong khối của lớp; caller là luồng ghi duy nhất, và chưa ai đọc vì
        // `ready` của expert chỉ bật trong `done`.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(place.block.ptr.add(start + before), slice) };
        (offset, dst)
    }

    pub(crate) fn part_count(&self, expert: usize) -> usize {
        self.place(expert).0.source.parts.len()
    }

    /// Byte của expert đã vào RAM.
    fn bytes(&self, expert: usize) -> &[u8] {
        let (place, start) = self.place(expert);
        // SAFETY: gọi sau khi thấy `ready` (Acquire), nên mọi lần ghi vào vùng này đã xong và không
        // ai ghi lại; vùng nằm trọn trong khối của lớp.
        unsafe { std::slice::from_raw_parts(place.block.ptr.add(start), place.len) }
    }

    /// Byte của `expert`, đợi nếu chưa vào RAM. Chưa ai đọc nó thì xếp thành việc gấp.
    pub(crate) fn get(&self, expert: usize) -> Result<&[u8], CacheError> {
        if self.ready[expert].load(Ordering::Acquire) {
            return Ok(self.bytes(expert));
        }
        let mut desk = self.desk();
        if desk.parts_left[expert].is_none() && !desk.dense.contains(&(expert / self.experts)) {
            self.hurry(&mut desk, expert);
            drop(desk);
            self.work.notify_all();
        } else {
            drop(desk);
        }
        self.wait(|_| self.ready[expert].load(Ordering::Acquire))?;
        Ok(self.bytes(expert))
    }

    fn wait(&self, reached: impl Fn(&Desk) -> bool) -> Result<(), CacheError> {
        let mut desk = self.desk();
        loop {
            if reached(&desk) {
                return Ok(());
            }
            if let Some(why) = &desk.failed {
                return Err(CacheError::Io(why.clone()));
            }
            desk = self.arrived.wait(desk).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Xếp việc gấp cho expert chưa ai nhận.
    fn hurry(&self, desk: &mut Desk, expert: usize) {
        if desk.parts_left[expert].is_none() {
            let parts = self.part_count(expert);
            desk.parts_left[expert] = Some(parts);
            desk.near.extend((0..parts).map(|part| (expert, part)));
            desk.sparse = true;
        }
    }

    /// Báo trước các expert sắp dùng. Lớp cần quá nửa thì dời việc nền tới đó; lớp cần ít thì xếp
    /// từng expert thành việc gấp, rồi việc nền đi tiếp từ lớp sau.
    pub(crate) fn want(&self, experts: impl Iterator<Item = usize>) {
        let mut need: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for expert in experts {
            if !self.ready[expert].load(Ordering::Acquire) {
                need.entry(expert / self.experts).or_default().push(expert);
            }
        }
        let Some(&last) = need.keys().next_back() else {
            return;
        };
        let mut desk = self.desk();
        let mut dense: Option<Range<usize>> = None;
        for (layer, experts) in need {
            let whole = experts.len() * 2 >= self.experts || desk.dense.contains(&layer);
            if whole && !desk.hold {
                let first = dense.map_or(layer, |range| range.start);
                dense = Some(first..layer + 1);
            } else {
                for expert in experts {
                    self.hurry(&mut desk, expert);
                }
            }
        }
        desk.dense = dense.unwrap_or_default();
        desk.sparse = desk.dense.is_empty();
        desk.front = if desk.dense.is_empty() {
            (last + 1) % self.layers.len()
        } else {
            desk.dense.start
        };
        drop(desk);
        self.work.notify_all();
    }

    /// Giữ ổ đĩa rảnh cho lần đọc khác: việc nền không nhận cụm mới tới khi bỏ `Hush`. Ai giữ nó thì
    /// không được đợi expert, vì expert đó có thể đang nằm trong phần việc nền.
    pub(crate) fn hush(self: &Arc<Self>) -> Hush {
        self.desk().near_busy += 1;
        Hush(self.clone())
    }

    /// Đợi tới khi `count` lớp đầu (theo thứ tự trong file) đã vào RAM đủ.
    pub(crate) fn wait_layers(&self, count: usize) -> Result<(), CacheError> {
        self.wait(|desk| desk.layer_left.iter().take(count).all(|&left| left == 0))
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Việc kế cho một luồng đọc, đợi nếu chưa có. Tối đa `far` luồng làm việc nền cùng lúc. `None`
    /// khi mọi expert đã có người nhận, hoặc lượt nạp dừng.
    pub(crate) fn take(&self, far: usize) -> Option<LoadJob> {
        let mut desk = self.desk();
        loop {
            if desk.stop || desk.failed.is_some() {
                return None;
            }
            if let Some((expert, part)) = desk.near.pop_front() {
                desk.near_busy += 1;
                return Some(LoadJob::Near { expert, part });
            }
            let far = if desk.sparse {
                far.min(LOAD_FAR_SPARSE)
            } else {
                far
            };
            if !desk.hold && desk.near_busy == 0 && desk.far_busy < far {
                let group = self.next_group(&mut desk)?;
                desk.far_busy += 1;
                return Some(LoadJob::Far(group));
            }
            desk = self.work.wait(desk).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Cụm expert chưa ai nhận, tìm từ lớp `front`.
    fn next_group(&self, desk: &mut Desk) -> Option<Vec<usize>> {
        let size = if desk.sparse {
            LOAD_GROUP_SPARSE
        } else {
            LOAD_GROUP
        };
        for step in 0..self.layers.len() {
            let layer = (desk.front + step) % self.layers.len();
            while desk.next[layer] < self.experts {
                let start = desk.next[layer];
                let end = (start + size).min(self.experts);
                desk.next[layer] = end;
                let group: Vec<usize> = (start..end)
                    .map(|id| layer * self.experts + id)
                    .filter(|&expert| desk.parts_left[expert].is_none())
                    .collect();
                if group.is_empty() {
                    continue;
                }
                for &expert in &group {
                    desk.parts_left[expert] = Some(self.part_count(expert));
                }
                return Some(group);
            }
        }
        None
    }

    /// Trả việc: mọi phần của `job` đã nằm trong RAM, hoặc đọc lỗi.
    pub(crate) fn done(&self, job: &LoadJob, read: Result<(), String>) {
        let mut desk = self.desk();
        let one;
        let (experts, all): (&[usize], bool) = match job {
            LoadJob::Near { expert, .. } => {
                desk.near_busy -= 1;
                one = [*expert];
                (&one, false)
            }
            LoadJob::Far(group) => {
                desk.far_busy -= 1;
                (group, true)
            }
        };
        match read {
            Err(why) => {
                desk.failed.get_or_insert(why);
            }
            Ok(()) => {
                for &expert in experts {
                    let left = desk.parts_left[expert].as_mut().expect("việc đã nhận");
                    *left = if all { 0 } else { *left - 1 };
                    if *left == 0 {
                        self.ready[expert].store(true, Ordering::Release);
                        desk.layer_left[expert / self.experts] -= 1;
                        let len = self.place(expert).0.len as u64;
                        if self.left.fetch_sub(len, Ordering::Relaxed) == len {
                            let _ = self.finished.set(Instant::now());
                        }
                    }
                }
            }
        }
        drop(desk);
        self.arrived.notify_all();
        self.work.notify_all();
    }

    /// Dừng lượt nạp: luồng đọc thôi nhận việc, người đang đợi nhận lỗi.
    pub(crate) fn stop(&self) {
        let mut desk = self.desk();
        desk.stop = true;
        if self.left() > 0 {
            desk.failed.get_or_insert(
                llmk_env::tr!("lượt nạp expert đã dừng", "expert loading was stopped").into(),
            );
        }
        drop(desk);
        self.arrived.notify_all();
        self.work.notify_all();
    }
}

/// Xem `LazyExperts::hush`.
pub(crate) struct Hush(Arc<LazyExperts>);

impl Drop for Hush {
    fn drop(&mut self) {
        self.0.desk().near_busy -= 1;
        self.0.work.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shelf(layers: u32, experts: usize) -> LazyExperts {
        let sources = (0..layers)
            .map(|layer| LayerSource {
                layer,
                parts: vec![
                    (u64::from(layer) * 1000, 8),
                    (u64::from(layer) * 1000 + 500, 4),
                ],
            })
            .collect();
        LazyExperts::new(sources, experts).unwrap()
    }

    #[test]
    fn forget_counts_only_ready_experts_once() {
        let all = shelf(1, 2);
        all.done(&all.take(1).unwrap(), Ok(()));
        // SAFETY: không ai đang dùng byte của hai expert.
        unsafe {
            assert_eq!(all.forget(vec![0, 0]), 12);
            assert_eq!(all.forget(vec![0]), 0);
        }
        assert_eq!(all.left(), 12);
        all.hold(false);
        all.done(&all.take(1).unwrap(), Ok(()));
        assert!(all.layer_full(0));
        assert_eq!(all.left(), 0);
    }

    #[test]
    fn a_waited_expert_goes_before_background_groups() {
        let all = shelf(3, 2 * LOAD_GROUP);
        let first = all.take(1).unwrap();
        assert_eq!(first, LoadJob::Far((0..LOAD_GROUP).collect()));
        let wanted = 2 * LOAD_GROUP + 3;
        all.want([1, wanted].into_iter());
        for part in 0..2 {
            let job = all.take(1).unwrap();
            assert_eq!(
                job,
                LoadJob::Near {
                    expert: wanted,
                    part
                }
            );
            assert!(!all.ready[wanted].load(Ordering::Acquire));
            all.done(&job, Ok(()));
        }
        assert_eq!(all.get(wanted).unwrap(), [0u8; 12]);
        all.done(&first, Ok(()));
        assert!(all.get(1).is_ok());
        // Expert 1 đã có luồng nền đọc nên không xếp lại; việc nền dời tới sau lớp vừa hỏi, rồi vòng
        // về phần còn thiếu.
        let mut order = Vec::new();
        while let Some(LoadJob::Far(group)) = all.take(1) {
            assert!(group.len() <= LOAD_GROUP_SPARSE);
            order.extend_from_slice(&group);
            all.done(&LoadJob::Far(group), Ok(()));
        }
        let layer = |at: usize| at * 2 * LOAD_GROUP..(at + 1) * 2 * LOAD_GROUP;
        let left = layer(2)
            .chain(LOAD_GROUP..2 * LOAD_GROUP)
            .chain(layer(1).filter(|&e| e != wanted));
        assert_eq!(order, left.collect::<Vec<_>>());
    }

    #[test]
    fn a_dense_request_moves_the_background_to_that_layer() {
        let experts = 2 * LOAD_GROUP;
        let all = shelf(3, experts);
        all.want(experts..experts + LOAD_GROUP + 1);
        assert_eq!(
            all.take(4).unwrap(),
            LoadJob::Far((experts..experts + LOAD_GROUP).collect())
        );
        // Đợi một expert của lớp đó không sinh việc gấp.
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| all.get(2 * experts - 1).map(<[u8]>::len));
            let job = all.take(4).unwrap();
            assert_eq!(
                job,
                LoadJob::Far((experts + LOAD_GROUP..2 * experts).collect())
            );
            all.done(&job, Ok(()));
            assert_eq!(waiter.join().unwrap().unwrap(), 12);
        });
    }

    #[test]
    fn background_waits_while_something_else_reads() {
        let all = Arc::new(shelf(2, LOAD_GROUP));
        let quiet = all.hush();
        all.want(std::iter::once(3));
        // Việc gấp vẫn chạy, việc nền thì đợi.
        let job = all.take(1).unwrap();
        assert_eq!(job, LoadJob::Near { expert: 3, part: 0 });
        all.done(&job, Ok(()));
        let job = all.take(1).unwrap();
        all.done(&job, Ok(()));
        std::thread::scope(|scope| {
            let next = scope.spawn(|| all.take(1));
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!next.is_finished());
            drop(quiet);
            let far = (LOAD_GROUP..LOAD_GROUP + LOAD_GROUP_SPARSE).collect();
            assert_eq!(next.join().unwrap(), Some(LoadJob::Far(far)));
        });
    }

    #[test]
    fn every_expert_is_handed_out_once_and_counted() {
        let all = shelf(2, LOAD_GROUP + 3);
        all.want([5, 2].into_iter());
        let mut seen = vec![0; 2 * (LOAD_GROUP + 3)];
        while let Some(job) = all.take(1) {
            match &job {
                LoadJob::Near { expert, .. } => seen[*expert] += 1,
                LoadJob::Far(group) => group.iter().for_each(|&e| seen[e] += 2),
            }
            all.done(&job, Ok(()));
        }
        assert!(seen.iter().all(|&n| n == 2), "{seen:?}");
        assert_eq!(all.left(), 0);
        assert!(all.layer_full(0) && all.layer_full(LOAD_GROUP + 3));
        all.wait_layers(2).unwrap();
    }

    #[test]
    fn a_failed_or_stopped_load_wakes_the_waiter() {
        let all = shelf(1, 4);
        let job = all.take(1).unwrap();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| all.get(2).map(<[u8]>::len));
            all.done(&job, Err("ổ đĩa hỏng".into()));
            assert!(waiter.join().unwrap().is_err());
        });
        assert!(all.take(1).is_none());
        let all = shelf(1, 4);
        all.stop();
        assert!(all.get(0).is_err());
    }
}
