//! Phiên suy luận: mở GGUF, chạy planner, giữ cache expert và gather hàng.

mod catalog;
mod error;
mod row_ahead;
pub use row_ahead::RowAhead;
mod row_pool;
mod spread;
pub use spread::expert_parts;

use std::path::Path;

use llmk_consts::engine::io::{EARLY_SLOTS, SPLIT_FROM};

pub use catalog::ExpertCatalog;

pub use error::SessionError;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use crate::cache::{CacheError, ExpertCache, ExpertKey, RowCache, gather_rows_cached_by};
use crate::gguf::{GgufIndex, TensorClass, TensorInfo, open};
use crate::hot_pool::HotPool;
use crate::io::FileReader;
use crate::plan::{ExpertMode, FilePlan, plan_file};

mod early;
mod early_stream;
mod experts;
mod late_stream;
use early::EarlyReads;
pub use early_stream::ReadEarly;
mod preload;
pub use preload::{ExpertLoad, ShareRam};
mod row_wait;
pub use row_wait::RowWait;

#[derive(Clone, Debug)]
pub struct SessionPlan {
    pub ram_bytes: u64,
    pub state_bytes: u64,
    pub file: FilePlan,
}

/// Một lần đọc của `with_experts_stream`: (chỉ số trượt, khóa, buffer) mỗi expert.
type RunJob = Vec<(usize, ExpertKey, Vec<u8>)>;

/// Báo hiệu giữa luồng đọc và luồng tính của `ExpertStream`.
struct StreamSync {
    /// Lỗi đọc đầu tiên.
    failed: Mutex<Option<String>>,
    cv: Condvar,
}

impl StreamSync {
    const fn new() -> Self {
        Self {
            failed: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    fn failed(&self) -> bool {
        self.failed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    fn notify(&self, failed: Option<String>) {
        let mut guard = self.failed.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(why) = failed {
            guard.get_or_insert(why);
        }
        self.cv.notify_all();
    }
}

static READY: StreamSync = StreamSync::new();

/// Expert trúng của `ExpertStream`: byte đã có, hoặc ô cache có thể còn đang nạp.
#[derive(Clone, Copy)]
enum Held<'a> {
    Bytes(&'a [u8]),
    Slot(&'a crate::cache::Blob),
}

/// M6: byte của một lô expert, có thể còn đang đọc. `get` đợi tới khi expert sẵn sàng.
pub struct ExpertStream<'a> {
    direct: Vec<Option<Held<'a>>>,
    miss: Vec<Option<usize>>,
    cells: &'a [OnceLock<Vec<u8>>],
    order: Vec<usize>,
    sync: &'a StreamSync,
    /// Expert trượt do `EarlyReads` đọc, và nơi cộng thời gian đợi (ns).
    pending: Option<(early_stream::Pending<'a>, &'a AtomicU64)>,
    /// Expert không giữ chỗ trong cache (`late_stream`): đọc khi `get` hỏi tới.
    late: Option<&'a late_stream::LateReads>,
}

impl<'a> ExpertStream<'a> {
    fn ready(blobs: &[&'a [u8]]) -> Self {
        Self {
            direct: blobs.iter().map(|b| Some(Held::Bytes(b))).collect(),
            miss: vec![None; blobs.len()],
            cells: &[],
            order: (0..blobs.len()).collect(),
            sync: &READY,
            pending: None,
            late: None,
        }
    }

    /// Đợi expert trượt thứ `m` và đưa nó vào ô, khi `EarlyReads` đọc nó.
    fn arrive(&self, m: usize) -> Result<&'a [u8], SessionError> {
        let cell = &self.cells[m];
        if let (None, Some((pending, waited))) = (cell.get(), &self.pending) {
            let start = std::time::Instant::now();
            let data = pending.early.wait(pending.keys[m]);
            waited.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let _ = cell.set(data.map_err(CacheError::Io)?);
        }
        let gone = || {
            SessionError::ExpertLayout(
                llmk_env::tr!("expert chưa đọc", "expert has not been read").into(),
            )
        };
        cell.get().map(Vec::as_slice).ok_or_else(gone)
    }

    pub fn len(&self) -> usize {
        self.direct.len()
    }

    pub fn is_empty(&self) -> bool {
        self.direct.is_empty()
    }

    /// Thứ tự nên lấy: expert đã có trước, rồi expert trượt theo thứ tự đọc.
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// Expert thứ `i` lấy được ngay, không phải đợi đọc.
    pub fn ready_now(&self, i: usize) -> bool {
        match self.miss.get(i).copied().flatten() {
            Some(m) if self.cells[m].get().is_some() => true,
            Some(m) => self.pending.as_ref().is_some_and(|(pending, _)| {
                // Lỗi đọc để `get` báo.
                match pending.early.take(pending.keys[m]) {
                    Some(Ok(data)) => self.cells[m].set(data).is_ok(),
                    _ => false,
                }
            }),
            None => match self.direct.get(i) {
                Some(Some(Held::Slot(crate::cache::Blob::Lazy { all, expert }))) => {
                    all.held(*expert) > 0
                }
                Some(Some(_)) => true,
                Some(None) => self.late.is_some_and(|late| late.ready(i)),
                None => false,
            },
        }
    }

    /// Byte của expert thứ `i` (theo thứ tự khóa), đợi nếu còn đang đọc.
    pub fn get(&self, i: usize) -> Result<&'a [u8], SessionError> {
        match self.direct.get(i) {
            Some(Some(Held::Bytes(bytes))) => return Ok(bytes),
            Some(Some(Held::Slot(blob))) => return Ok(blob.bytes()?),
            _ => {}
        }
        let Some(m) = self.miss.get(i).copied().flatten() else {
            let late = self.late.map(|late| late.get(i));
            return late.unwrap_or_else(|| Err(late_stream::mismatch()));
        };
        if self.pending.is_some() {
            return self.arrive(m);
        }
        let cell = &self.cells[m];
        if let Some(data) = cell.get() {
            return Ok(data);
        }
        let mut failed = self.sync.failed.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(data) = cell.get() {
                return Ok(data);
            }
            if let Some(why) = &*failed {
                return Err(SessionError::Cache(CacheError::Io(why.clone())));
            }
            failed = self.sync.cv.wait(failed).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// `LLMK_READ_GAP` (mặc định 1) và `LLMK_READ_RUN` (mặc định 16): gộp expert cách nhau tối đa
/// `gap` ID, tối đa `run` ID mỗi lần đọc.
fn read_gap_run() -> (u32, u32) {
    use std::sync::OnceLock;
    static V: OnceLock<(u32, u32)> = OnceLock::new();
    *V.get_or_init(|| {
        let get = |var: &llmk_env::Var, default: u32| {
            var.parse::<u32>().map_or(default, |v| v.clamp(1, 256))
        };
        (get(&llmk_env::READ_GAP, 1), get(&llmk_env::READ_RUN, 16))
    })
}

/// M5: đọc các expert trượt bằng tối đa `par` reader phụ, mỗi luồng một đoạn liền của lô.
fn read_batch(
    catalog: &ExpertCatalog,
    reader: &mut FileReader,
    bufs: &mut [(ExpertKey, Vec<u8>)],
    len: usize,
    par: usize,
) -> Result<(), crate::cache::CacheError> {
    let _ = len;
    let (gap, run) = read_gap_run();
    // Xếp theo (lớp, ID) để expert kề nhau trong file gộp thành một lần đọc lớn.
    let mut items: Vec<&mut (ExpertKey, Vec<u8>)> = bufs.iter_mut().collect();
    items.sort_by_key(|item| item.0);
    let fill = |r: &mut FileReader,
                part: &mut [&mut (ExpertKey, Vec<u8>)]|
     -> Result<(), CacheError> { catalog.read_sorted(r, part, gap, run) };
    let n = par.min(items.len());
    if n < 2 {
        return fill(reader, &mut items);
    }
    let workers = reader
        .workers(n)
        .map_err(|err| CacheError::Io(err.to_string()))?;
    let per = items.len().div_ceil(n);
    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks_mut(per)
            .zip(workers.iter_mut())
            .map(|(part, r)| scope.spawn(move || fill(r, part)))
            .collect();
        let mut out = Ok(());
        for handle in handles {
            let got = handle.join().unwrap_or_else(|_| {
                Err(CacheError::Io(
                    llmk_env::tr!(
                        "luồng đọc expert dừng bất thường",
                        "expert reader thread stopped unexpectedly"
                    )
                    .into(),
                ))
            });
            if out.is_ok() {
                out = got;
            }
        }
        out
    })
}

/// Số luồng đọc hàng gather (bảng PLE, embedding) còn thiếu trong cache (`LLMK_ROW_READ`,
/// mặc định 16, giới hạn 1–64; `1`: đọc tuần tự). Đo trên NVMe MSI M450 ngày 14/12/2026, hàng
/// 88 byte rải trong bảng 14 GB: 1 luồng khoảng 170–190 µs mỗi hàng, 16 luồng khoảng 17 µs
/// (thông lượng, khi lô đủ lớn).
fn row_reads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        llmk_env::ROW_READ
            .parse::<usize>()
            .map_or(16, |n| n.clamp(1, 64))
    })
}

/// Đọc các hàng tại `positions` (offset tăng dần) vào `buf` theo đúng thứ tự: qua nhóm luồng
/// bền khi có từ 2 hàng (tạo lần đầu cần, `LLMK_ROW_READ` luồng), ngược lại tuần tự bằng
/// `reader`. Nhóm hỏng (luồng dừng) thì bỏ nhóm, đọc tuần tự.
fn read_rows(
    reader: &mut FileReader,
    pool: &mut Option<row_pool::RowPool>,
    positions: &[u64],
    buf: &mut [u8],
) -> Result<(), crate::cache::CacheError> {
    use crate::cache::RandomRead;
    // Chỉ tăng đồng thời cho lượt gom lớn. Không giữ thêm luồng sang decode.
    let mut wide;
    let pool = if positions.len() >= 16384
        && let Some(n) =
            Some(llmk_env::GPU_PLE_READ.parse::<usize>().unwrap_or(48)).filter(|&v| v >= 2)
    {
        wide = row_pool::RowPool::new(reader, n.min(64));
        &mut wide
    } else {
        pool
    };
    let n = row_reads();
    if n >= 2 && positions.len() >= 2 {
        if pool.is_none() {
            *pool = row_pool::RowPool::new(reader, n);
        }
        if let Some(p) = pool.as_mut() {
            match p.read(positions, buf) {
                Ok(()) => return Ok(()),
                Err(Some(err)) => return Err(err),
                Err(None) => *pool = None,
            }
        }
    }
    let row = buf.len() / positions.len().max(1);
    for (&pos, dst) in positions.iter().zip(buf.chunks_mut(row)) {
        reader.read_at(pos, dst)?;
    }
    Ok(())
}

/// Địa chỉ bảng gather cố định, chỉ dùng với Session đã tạo nó.
#[derive(Clone, Copy)]
pub struct GatherPlan {
    base: u64,
    rows: u64,
    row_bytes: usize,
    ty: crate::GgmlType,
}

impl GatherPlan {
    pub fn row_bytes(self) -> usize {
        self.row_bytes
    }
    pub fn ty(self) -> crate::GgmlType {
        self.ty
    }
}

/// Runtime một model: reader đĩa, cache expert theo `plan`, chỉ mục tensor.
pub struct Session {
    index: GgufIndex,
    plan: SessionPlan,
    catalog: Option<ExpertCatalog>,
    expert_cache: ExpertCache<FileReader>,
    row_cache: RowCache,
    /// Luồng đọc hàng gather, tạo lần đầu cần (`read_rows`).
    row_pool: Option<row_pool::RowPool>,
    hot_pool: HotPool,
    /// Luồng đọc expert lớn, khi expert xếp theo `spread.rs`.
    early: Option<EarlyReads>,
}

impl Session {
    pub fn open(path: &Path, ram_bytes: u64, state_bytes: u64) -> Result<Self, SessionError> {
        Self::open_index(path, open(path)?, ram_bytes, state_bytes, false)
    }

    /// `index`: mục lục đã đọc từ chính `path`. `mapped`: tensor resident đọc thẳng từ file ánh xạ
    /// thay vì giữ một bản trong RAM. Dùng khi card giữ bản chính, xem `release_residents`.
    pub fn open_index(
        path: &Path,
        index: GgufIndex,
        ram_bytes: u64,
        state_bytes: u64,
        mapped: bool,
    ) -> Result<Self, SessionError> {
        let file = plan_file(&index, ram_bytes, state_bytes)?;
        if !file.decision.can_run() {
            return Err(SessionError::CannotRun {
                shortfall_bytes: file.decision.shortfall_bytes,
                expert_shortfall_bytes: file.decision.expert_shortfall_bytes,
            });
        }
        let mut catalog = if file.expert_read_if_all_miss.is_some() {
            Some(ExpertCatalog::build(&index, &file)?)
        } else {
            None
        };
        let slots = usize::try_from(file.decision.slots).map_err(|_| {
            SessionError::ExpertLayout(
                llmk_env::tr!("quá nhiều slot cache expert", "too many expert cache slots").into(),
            )
        })?;
        let mut reader = FileReader::open(path)?;
        let hot_pool = if mapped {
            HotPool::map(std::fs::File::open(path)?, &index)?
        } else {
            HotPool::load(&reader, &index)?
        };
        // LRU đọc expert từ đĩa trong lúc decode: đọc không đệm để page cache của hệ điều
        // hành không giữ thêm một bản expert ngoài ngân sách `--ram`. Preload đọc một lần
        // rồi giữ trong RAM nên vẫn đọc qua page cache.
        let (mut early, mut slots) = (None, slots);
        if file.decision.mode == ExpertMode::Lru && reader.enable_direct(path)? {
            llmk_env::say!(
                "llmk: cache expert LRU đọc không đệm",
                "llmk: LRU expert cache uses unbuffered reads"
            );
            if let Some(catalog) = catalog
                .as_mut()
                .filter(|c| c.per_expert_bytes >= SPLIT_FROM)
            {
                catalog.spread_out();
                if catalog.spread() {
                    // Chỗ cho expert đọc sớm lấy từ cache, để không vượt mức RAM đã cho.
                    let aside = EARLY_SLOTS.min(slots / 16);
                    slots -= aside;
                    let spare = vec![Vec::new(); aside];
                    let reads = EarlyReads::start(&reader, spare);
                    early = Some(reads.map_err(|err| CacheError::Io(err.to_string()))?);
                }
            }
        }
        let expert_cache = ExpertCache::new(reader, slots);
        let row_cache = RowCache::new(file.decision.ngram_cache_bytes);
        Ok(Self {
            index,
            plan: SessionPlan {
                ram_bytes,
                state_bytes,
                file,
            },
            catalog,
            expert_cache,
            row_cache,
            row_pool: None,
            hot_pool,
            early,
        })
    }

    pub fn index(&self) -> &GgufIndex {
        &self.index
    }

    pub fn plan(&self) -> &SessionPlan {
        &self.plan
    }

    pub fn expert_cache(&self) -> &ExpertCache<FileReader> {
        &self.expert_cache
    }

    pub fn expert_cache_mut(&mut self) -> &mut ExpertCache<FileReader> {
        &mut self.expert_cache
    }

    /// Bỏ cache động giữa hai mục độc lập. Không đổi địa chỉ expert preload đã ghim.
    pub fn reset_expert_lru(&mut self) -> Result<(), SessionError> {
        if self.plan.file.decision.mode == ExpertMode::Lru {
            self.expert_cache.clear_idle()?;
        }
        Ok(())
    }

    pub fn row_cache(&self) -> &RowCache {
        &self.row_cache
    }

    pub fn row_cache_mut(&mut self) -> &mut RowCache {
        &mut self.row_cache
    }

    /// Trả RAM của các tensor resident đang ánh xạ mà `on_card` nhận: card đã có bản của chúng.
    pub fn release_residents(&self, on_card: impl Fn(&str) -> bool) {
        self.hot_pool.release_pages(on_card);
    }

    pub fn hot_pool(&self) -> &HotPool {
        &self.hot_pool
    }

    /// Byte tensor resident đã nạp lúc mở phiên.
    /// Tra tên một lần; đọc lại bằng `resident` không cần băm tên.
    pub fn resident_id(&self, name: &str) -> Result<crate::ResidentId, SessionError> {
        self.hot_pool.id(name).ok_or_else(|| {
            SessionError::ExpertLayout(llmk_env::text!(
                "tensor resident không có trong HotPool: {name}",
                "resident tensor not in HotPool: {name}"
            ))
        })
    }

    pub fn resident(&self, id: crate::ResidentId) -> &[u8] {
        self.hot_pool.get(id)
    }

    pub fn resident_tensor(&self, name: &str) -> Result<&[u8], SessionError> {
        self.hot_pool.tensor(name).ok_or_else(|| {
            SessionError::ExpertLayout(llmk_env::text!(
                "tensor resident không có trong HotPool: {name}",
                "resident tensor not in HotPool: {name}"
            ))
        })
    }

    /// Byte của mọi expert đã preload, theo (lớp, expert). Rỗng ở chế độ LRU.
    ///
    /// Preload chỉ chạy khi cache đủ slot cho mọi expert, nên không slot nào bị thu hồi: địa
    /// chỉ và nội dung các vùng này giữ nguyên tới khi `Session` bị huỷ. Đường GPU dựa vào đó
    /// để ghim chúng (`LLMK_GPU_PIN_RAM`).
    pub fn preloaded_experts(&self) -> Vec<&[u8]> {
        if self.plan.file.decision.mode != ExpertMode::Preload {
            return Vec::new();
        }
        self.expert_cache.resident()
    }

    pub fn catalog(&self) -> Result<&ExpertCatalog, SessionError> {
        self.catalog.as_ref().ok_or_else(|| {
            SessionError::ExpertLayout(
                llmk_env::tr!(
                    "model không có expert routed để cache",
                    "model has no routed experts to cache"
                )
                .into(),
            )
        })
    }

    fn tensor_named(&self, name: &str) -> Result<Option<&TensorInfo>, SessionError> {
        Ok(self.index.tensors.iter().find(|t| t.name == name))
    }

    /// Forward một token qua graph model **không** chạy ở lớp này.
    ///
    /// Dùng `llmk_decoder::QwenForwardSession::step_token` hoặc `GreedyDecoder::step_token`
    /// sau `Session::open` trong crate qwen4.
    pub fn step_token(&mut self, _token_id: u32) -> Result<(), SessionError> {
        Err(SessionError::ForwardPending)
    }
}

#[cfg(test)]
mod tests;
