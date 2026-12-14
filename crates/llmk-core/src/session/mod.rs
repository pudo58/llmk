//! Phiên suy luận: mở GGUF, chạy planner, giữ cache expert và gather hàng.

mod catalog;
mod error;

use std::path::Path;

pub use catalog::ExpertCatalog;

pub use error::SessionError;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use crate::cache::{ExpertCache, ExpertKey, RowCache, gather_rows_cached};
use crate::gguf::{GgufIndex, TensorClass, TensorInfo, open};
use crate::hot_pool::HotPool;
use crate::io::FileReader;
use crate::plan::{ExpertMode, FilePlan, plan_file};

#[derive(Clone, Debug)]
pub struct SessionPlan {
    pub ram_bytes: u64,
    pub state_bytes: u64,
    pub file: FilePlan,
}

/// `LLMK_DIRECT_IO=0` tắt đọc không đệm cho cache expert LRU (mặc định bật).
fn direct_io_wanted() -> bool {
    llmk_env::DIRECT_IO.on()
}

/// `LLMK_PREFILL_STREAM` (mặc định bật): `with_experts_stream` tính trong lúc còn đọc.
fn stream_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PREFILL_STREAM.on())
}

/// Một lần đọc của `with_experts_stream`: (chỉ số trượt, khóa, buffer) mỗi expert.
type RunJob = Vec<(usize, ExpertKey, Vec<u8>)>;

/// Báo hiệu giữa luồng đọc và luồng tính của `ExpertStream`.
struct StreamSync {
    failed: Mutex<bool>,
    cv: Condvar,
}

impl StreamSync {
    const fn new() -> Self {
        Self {
            failed: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn failed(&self) -> bool {
        *self.failed.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn notify(&self, failed: bool) {
        let mut guard = self.failed.lock().unwrap_or_else(|e| e.into_inner());
        if failed {
            *guard = true;
        }
        self.cv.notify_all();
    }
}

static READY: StreamSync = StreamSync::new();

/// M6: byte của một lô expert, có thể còn đang đọc. `get` đợi tới khi expert sẵn sàng.
pub struct ExpertStream<'a> {
    direct: Vec<Option<&'a [u8]>>,
    miss: Vec<Option<usize>>,
    cells: &'a [OnceLock<Vec<u8>>],
    order: Vec<usize>,
    sync: &'a StreamSync,
}

impl<'a> ExpertStream<'a> {
    fn ready(blobs: &[&'a [u8]]) -> Self {
        Self {
            direct: blobs.iter().map(|b| Some(*b)).collect(),
            miss: vec![None; blobs.len()],
            cells: &[],
            order: (0..blobs.len()).collect(),
            sync: &READY,
        }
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

    /// Byte của expert thứ `i` (theo thứ tự khóa), đợi nếu còn đang đọc.
    pub fn get(&self, i: usize) -> Result<&'a [u8], SessionError> {
        if let Some(bytes) = self.direct.get(i).copied().flatten() {
            return Ok(bytes);
        }
        let m = self
            .miss
            .get(i)
            .copied()
            .flatten()
            .ok_or_else(|| SessionError::ExpertLayout("chỉ số expert lệch".into()))?;
        let cell = &self.cells[m];
        if let Some(data) = cell.get() {
            return Ok(data);
        }
        let mut failed = self.sync.failed.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(data) = cell.get() {
                return Ok(data);
            }
            if *failed {
                return Err(SessionError::ExpertLayout("đọc expert lỗi".into()));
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
    use crate::cache::CacheError;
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
            let got = handle
                .join()
                .unwrap_or_else(|_| Err(CacheError::Io("luồng đọc expert dừng bất thường".into())));
            if out.is_ok() {
                out = got;
            }
        }
        out
    })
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
    hot_pool: HotPool,
}

impl Session {
    pub fn open(path: &Path, ram_bytes: u64, state_bytes: u64) -> Result<Self, SessionError> {
        let index = open(path)?;
        let file = plan_file(&index, ram_bytes, state_bytes)?;
        if !file.decision.can_run() {
            return Err(SessionError::CannotRun {
                shortfall_bytes: file.decision.shortfall_bytes,
                expert_shortfall_bytes: file.decision.expert_shortfall_bytes,
            });
        }
        let catalog = if file.expert_read_if_all_miss.is_some() {
            Some(ExpertCatalog::build(&index, &file)?)
        } else {
            None
        };
        let slots = usize::try_from(file.decision.slots)
            .map_err(|_| SessionError::ExpertLayout("quá nhiều slot cache expert".into()))?;
        let mut reader = FileReader::open(path)?;
        let hot_pool = HotPool::load(&mut reader, &index)?;
        // LRU đọc expert từ đĩa trong lúc decode: đọc không đệm để page cache của hệ điều
        // hành không giữ thêm một bản expert ngoài ngân sách `--ram`. Preload đọc một lần
        // rồi giữ trong RAM nên vẫn đọc qua page cache.
        if file.decision.mode == ExpertMode::Lru
            && direct_io_wanted()
            && reader.enable_direct(path)?
        {
            eprintln!("llmk: cache expert LRU đọc không đệm (LLMK_DIRECT_IO=0 để tắt)");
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
            hot_pool,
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

    pub fn row_cache(&self) -> &RowCache {
        &self.row_cache
    }

    pub fn row_cache_mut(&mut self) -> &mut RowCache {
        &mut self.row_cache
    }

    pub fn hot_pool(&self) -> &HotPool {
        &self.hot_pool
    }

    /// Byte tensor resident đã nạp lúc mở phiên.
    /// Tra tên một lần; đọc lại bằng `resident` không cần băm tên.
    pub fn resident_id(&self, name: &str) -> Result<crate::ResidentId, SessionError> {
        self.hot_pool.id(name).ok_or_else(|| {
            SessionError::ExpertLayout(format!("tensor resident không có trong HotPool: {name}"))
        })
    }

    pub fn resident(&self, id: crate::ResidentId) -> &[u8] {
        self.hot_pool.get(id)
    }

    pub fn resident_tensor(&self, name: &str) -> Result<&[u8], SessionError> {
        self.hot_pool.tensor(name).ok_or_else(|| {
            SessionError::ExpertLayout(format!("tensor resident không có trong HotPool: {name}"))
        })
    }

    /// Khi planner chọn preload, đọc hết expert vào RAM trước token đầu.
    /// Lần sau không đọc đĩa. Chế độ LRU trả 0.
    pub fn preload_routed_experts(&mut self) -> Result<u64, SessionError> {
        if self.plan.file.decision.mode != ExpertMode::Preload {
            return Ok(0);
        }
        let Some(catalog) = self.catalog.clone() else {
            return Ok(0);
        };
        let total = catalog.experts_per_layer as u64 * catalog.layer_count() as u64;
        Ok(catalog.preload(&mut self.expert_cache, |done, _| {
            if total < 1024 || done == 0 || !done.is_multiple_of(2048) {
                return;
            }
            eprintln!("llmk: RAM expert {done}/{total}");
            let _ = std::io::Write::flush(&mut std::io::stderr());
        })?)
    }

    pub fn catalog(&self) -> Result<&ExpertCatalog, SessionError> {
        self.catalog.as_ref().ok_or_else(|| {
            SessionError::ExpertLayout("model không có expert routed để cache".into())
        })
    }

    /// Giữ expert trong cache, gọi `f` với byte đã nạp, rồi nhả slot.
    pub fn with_expert<R>(
        &mut self,
        key: ExpertKey,
        f: impl FnOnce(&[u8]) -> Result<R, SessionError>,
    ) -> Result<R, SessionError> {
        let catalog = self.catalog.as_ref().ok_or_else(|| {
            SessionError::ExpertLayout("model không có expert routed để cache".into())
        })?;
        let len = catalog.per_expert_bytes;
        let slot = self.expert_cache.acquire_fill(key, len, |reader, buf| {
            catalog.read_expert(reader, key, buf)
        })?;
        let bytes = self.expert_cache.bytes(slot)?;
        let out = f(bytes)?;
        self.expert_cache.release(slot)?;
        Ok(out)
    }

    /// Giữ cùng lúc nhiều expert trong cache rồi gọi `f` với byte của từng expert, đúng thứ
    /// tự `keys`. Không chép expert ra ngoài cache. Cần ít nhất `keys.len()` slot rảnh hoặc
    /// đã chứa khoá; nếu không, trả lỗi `NoFreeSlot` và không giữ slot nào.
    pub fn with_experts<R>(
        &mut self,
        keys: &[ExpertKey],
        f: impl FnOnce(&[&[u8]]) -> Result<R, SessionError>,
    ) -> Result<R, SessionError> {
        let catalog = self.catalog.as_ref().ok_or_else(|| {
            SessionError::ExpertLayout("model không có expert routed để cache".into())
        })?;
        let len = catalog.per_expert_bytes;
        let mut held = Vec::with_capacity(keys.len());
        let mut failure = None;
        // M5: expert trượt RAM của cả lô đọc song song bằng nhiều handle (cùng byte, cùng slot).
        let par = FileReader::par_reads();
        let batch = par > 1 && keys.len() > 1 && {
            let mut seen = std::collections::HashSet::with_capacity(keys.len());
            keys.iter().all(|k| seen.insert(*k))
        };
        if batch {
            match self.expert_cache.acquire_batch(keys, len, |reader, bufs| {
                read_batch(catalog, reader, bufs, len, par)
            }) {
                Ok(slots) => held = slots,
                Err(err) => failure = Some(SessionError::from(err)),
            }
        } else {
            for &key in keys {
                match self.expert_cache.acquire_fill(key, len, |reader, buf| {
                    catalog.read_expert(reader, key, buf)
                }) {
                    Ok(slot) => held.push(slot),
                    Err(err) => {
                        failure = Some(SessionError::from(err));
                        break;
                    }
                }
            }
        }
        let result = match failure {
            Some(err) => Err(err),
            None => {
                let views: Result<Vec<&[u8]>, _> = held
                    .iter()
                    .map(|&slot| self.expert_cache.bytes(slot))
                    .collect();
                match views {
                    Ok(views) => f(&views),
                    Err(err) => Err(err.into()),
                }
            }
        };
        // Nhả mọi slot đã giữ, kể cả khi `f` hay một lần đọc lỗi.
        let mut release_err = None;
        for slot in held {
            if let Err(err) = self.expert_cache.release(slot) {
                release_err.get_or_insert(SessionError::from(err));
            }
        }
        match (result, release_err) {
            (Ok(_), Some(err)) => Err(err),
            (result, _) => result,
        }
    }

    /// M6: như `with_experts`, nhưng gọi `f` ngay sau khi giữ chỗ, trong lúc các luồng đọc
    /// (`LLMK_PAR_READ`) còn đọc expert trượt theo thứ tự (lớp, ID). `ExpertStream::get` đợi
    /// đúng expert cần; `order` là thứ tự nên dùng (trúng trước, rồi trượt theo thứ tự đọc).
    /// Slot, thứ tự LRU và byte giống hệt `with_experts`. `LLMK_PREFILL_STREAM=0` tắt.
    pub fn with_experts_stream<R>(
        &mut self,
        keys: &[ExpertKey],
        f: impl FnOnce(&ExpertStream<'_>) -> Result<R, SessionError>,
    ) -> Result<R, SessionError> {
        let par = FileReader::par_reads();
        let distinct = {
            let mut seen = std::collections::HashSet::with_capacity(keys.len());
            keys.iter().all(|k| seen.insert(*k))
        };
        if par < 2 || keys.len() < 2 || !distinct || !stream_on() {
            return self.with_experts(keys, |blobs| f(&ExpertStream::ready(blobs)));
        }
        let catalog = self.catalog.as_ref().ok_or_else(|| {
            SessionError::ExpertLayout("model không có expert routed để cache".into())
        })?;
        let len = catalog.per_expert_bytes;
        let mut pool = self
            .expert_cache
            .reader_mut()
            .take_workers(par)
            .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
        let mut batch = match self.expert_cache.reserve_batch(keys, len) {
            Ok(batch) => batch,
            Err(err) => {
                self.expert_cache.reader_mut().put_workers(pool);
                return Err(err.into());
            }
        };
        let bufs = std::mem::take(&mut batch.bufs);
        let n_miss = bufs.len();
        let mut miss_of = vec![None; keys.len()];
        for (m, &pos) in batch.miss_at.iter().enumerate() {
            miss_of[pos] = Some(m);
        }
        // Lần đọc: expert trượt xếp (lớp, ID), gộp như `read_sorted`; luồng lấy lần đọc theo thứ tự.
        let (gap, run) = read_gap_run();
        let mut ord: Vec<usize> = (0..n_miss).collect();
        ord.sort_by_key(|&m| bufs[m].0);
        let mut runs: Vec<Vec<usize>> = Vec::new();
        for &m in &ord {
            let key = bufs[m].0;
            let join = runs.last().is_some_and(|r: &Vec<usize>| {
                let first = bufs[r[0]].0;
                let prev = bufs[r[r.len() - 1]].0;
                prev.layer == key.layer
                    && key.expert > prev.expert
                    && key.expert - prev.expert <= gap.max(1)
                    && key.expert - first.expert < run.max(1)
            });
            match runs.last_mut() {
                Some(r) if join => r.push(m),
                _ => runs.push(vec![m]),
            }
        }
        let mut owned: Vec<Option<(ExpertKey, Vec<u8>)>> = bufs.into_iter().map(Some).collect();
        let jobs: Vec<Mutex<RunJob>> = runs
            .iter()
            .map(|r| {
                Mutex::new(
                    r.iter()
                        .filter_map(|&m| owned[m].take().map(|(k, v)| (m, k, v)))
                        .collect(),
                )
            })
            .collect();
        let cells: Vec<OnceLock<Vec<u8>>> = (0..n_miss).map(|_| OnceLock::new()).collect();
        let sync = StreamSync::new();
        let next = AtomicUsize::new(0);
        let io_ns = AtomicU64::new(0);
        let mut order: Vec<usize> = (0..keys.len()).filter(|&i| miss_of[i].is_none()).collect();
        order.extend(ord.iter().map(|&m| batch.miss_at[m]));
        let direct: Vec<Option<&[u8]>> = batch
            .slots
            .iter()
            .enumerate()
            .map(|(i, &slot)| {
                if miss_of[i].is_none() {
                    self.expert_cache.bytes(slot).ok()
                } else {
                    None
                }
            })
            .collect();
        let threads = par.min(runs.len());
        let start = std::time::Instant::now();
        let result = {
            let (jobs, cells, sync, next, io_ns) = (&jobs, &cells, &sync, &next, &io_ns);
            std::thread::scope(|scope| {
                for reader in pool.iter_mut().take(threads) {
                    scope.spawn(move || {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= jobs.len() || sync.failed() {
                                break;
                            }
                            let mut items = std::mem::take(
                                &mut *jobs[i].lock().unwrap_or_else(|e| e.into_inner()),
                            );
                            let mut pairs: Vec<(ExpertKey, Vec<u8>)> = items
                                .iter_mut()
                                .map(|(_, k, v)| (*k, std::mem::take(v)))
                                .collect();
                            let mut refs: Vec<&mut (ExpertKey, Vec<u8>)> =
                                pairs.iter_mut().collect();
                            let read = catalog.read_sorted(reader, &mut refs, gap, run);
                            drop(refs);
                            match read {
                                Ok(()) => {
                                    for ((m, _, _), (_, data)) in items.iter().zip(pairs) {
                                        let _ = cells[*m].set(data);
                                    }
                                    sync.notify(false);
                                }
                                Err(_) => sync.notify(true),
                            }
                            let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            io_ns.fetch_max(ns, Ordering::Relaxed);
                        }
                    });
                }
                let stream = ExpertStream {
                    direct,
                    miss: miss_of,
                    cells,
                    order,
                    sync,
                };
                f(&stream)
            })
        };
        self.expert_cache.reader_mut().put_workers(pool);
        self.expert_cache.add_io_ns(io_ns.load(Ordering::Relaxed));
        let mut filled = Vec::with_capacity(n_miss);
        for (m, cell) in cells.into_iter().enumerate() {
            if let Some(data) = cell.into_inner() {
                filled.push((keys[batch.miss_at[m]], data));
            }
        }
        let held = match self.expert_cache.commit_batch(batch, filled, len) {
            Ok(held) => held,
            Err(err) => return result.and(Err(err.into())),
        };
        let mut release_err = None;
        for slot in held {
            if let Err(err) = self.expert_cache.release(slot) {
                release_err.get_or_insert(SessionError::from(err));
            }
        }
        match (result, release_err) {
            (Ok(_), Some(err)) => Err(err),
            (result, _) => result,
        }
    }

    /// Đọc các hàng của tensor gather/n-gram theo chỉ số hàng (trục cuối ggml).
    pub fn gather_tensor_rows(
        &mut self,
        name: &str,
        row_indices: &[u32],
        dst: &mut [u8],
    ) -> Result<u64, SessionError> {
        let table = self.gather_plan(name)?;
        self.gather_rows(table, row_indices, dst)
    }

    pub fn gather_plan(&self, name: &str) -> Result<GatherPlan, SessionError> {
        let tensor = self
            .tensor_named(name)?
            .ok_or_else(|| SessionError::ExpertLayout(format!("không thấy tensor {name}")))?;
        match tensor.class {
            TensorClass::Gather | TensorClass::Ngram => {}
            _ => {
                return Err(SessionError::ExpertLayout(format!(
                    "tensor {} không phải gather/ngram",
                    tensor.name
                )));
            }
        }
        let axis = tensor
            .dims
            .last()
            .copied()
            .filter(|n| *n > 0)
            .ok_or_else(|| SessionError::ExpertLayout("tensor không có chiều gather".into()))?;
        let row_bytes = tensor
            .nbytes
            .checked_div(axis)
            .ok_or_else(|| SessionError::ExpertLayout("kích thước hàng không nguyên".into()))?;
        let base = self
            .index
            .data_start
            .checked_add(tensor.offset)
            .ok_or_else(|| SessionError::ExpertLayout("offset tensor tràn".into()))?;
        if !tensor.nbytes.is_multiple_of(axis) || row_bytes == 0 {
            return Err(SessionError::ExpertLayout(format!(
                "kích thước hàng {name} không hợp lệ"
            )));
        }
        Ok(GatherPlan {
            base,
            rows: axis,
            row_bytes: usize::try_from(row_bytes)
                .map_err(|_| SessionError::ExpertLayout("hàng quá lớn".into()))?,
            ty: tensor.ty,
        })
    }

    /// Dùng cùng cache với gather_tensor_rows, không dò tên trong chỉ mục.
    pub fn gather_rows(
        &mut self,
        table: GatherPlan,
        row_indices: &[u32],
        dst: &mut [u8],
    ) -> Result<u64, SessionError> {
        if row_indices.iter().any(|&row| u64::from(row) >= table.rows) {
            return Err(SessionError::ExpertLayout(
                "hàng vượt kích thước bảng".into(),
            ));
        }
        let moved = gather_rows_cached(
            &mut self.row_cache,
            self.expert_cache.reader_mut(),
            table.base,
            table.row_bytes as u64,
            row_indices,
            dst,
        )?;
        Ok(moved)
    }

    fn tensor_named(&self, name: &str) -> Result<Option<&TensorInfo>, SessionError> {
        Ok(self.index.tensors.iter().find(|t| t.name == name))
    }

    /// Forward một token qua graph model **không** chạy ở lớp này.
    ///
    /// Dùng `llmk_qwen4::QwenForwardSession::step_token` hoặc `GreedyDecoder::step_token`
    /// sau `Session::open` trong crate qwen4.
    pub fn step_token(&mut self, _token_id: u32) -> Result<(), SessionError> {
        Err(SessionError::ForwardPending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, OutValue, TensorOut, write_gguf};
    #[test]
    fn session_opens_and_loads_expert_through_cache() {
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(1)),
            ("llama.expert_count".into(), OutValue::U32(4)),
            ("llama.expert_used_count".into(), OutValue::U32(1)),
        ];
        let mut expert_data = vec![0u8; 800];
        for e in 0..4u8 {
            expert_data[e as usize * 200] = e + 1;
        }
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 10],
                ty: GgmlType::F32,
                data: vec![0; 160],
            },
            TensorOut {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![200],
                ty: GgmlType::F32,
                data: expert_data,
            },
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-session-open-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mut session = Session::open(&path, 10_000, 0).unwrap();
        let first = session
            .with_expert(
                ExpertKey {
                    layer: 0,
                    expert: 1,
                },
                |buf| Ok(buf[0]),
            )
            .unwrap();
        assert_eq!(first, 2);
        let again = session
            .with_expert(
                ExpertKey {
                    layer: 0,
                    expert: 1,
                },
                |buf| Ok(buf[0]),
            )
            .unwrap();
        assert_eq!(again, 2);
        assert_eq!(session.expert_cache().read_count(), 1);
        let keys = [3u32, 1, 0, 1].map(|expert| ExpertKey { layer: 0, expert });
        let firsts = session
            .with_experts(&keys, |blobs| {
                Ok(blobs.iter().map(|b| b[0]).collect::<Vec<_>>())
            })
            .unwrap();
        assert_eq!(firsts, vec![4, 2, 1, 2]);
        // Expert 1 đã có trong cache; 3 và 0 mới đọc. Khoá lặp không đọc lại.
        assert_eq!(session.expert_cache().read_count(), 3);
        let err = session.with_experts(&keys, |_| Err::<(), _>(SessionError::ForwardPending));
        assert!(matches!(err, Err(SessionError::ForwardPending)));
        // Lỗi trong `f` được trả nguyên và không làm hỏng cache: lần sau vẫn trúng, không đọc thêm.
        let again = session
            .with_experts(&keys[..1], |blobs| Ok(blobs[0][0]))
            .unwrap();
        assert_eq!(again, 4);
        assert_eq!(session.expert_cache().read_count(), 3);
        assert!(session.resident_tensor("token_embd.weight").is_err());
        let err = session.step_token(7).unwrap_err();
        assert!(matches!(err, SessionError::ForwardPending));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn preload_reads_each_expert_once() {
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(1)),
            ("llama.expert_count".into(), OutValue::U32(4)),
            ("llama.expert_used_count".into(), OutValue::U32(1)),
        ];
        let mut expert_data = vec![0u8; 800];
        for e in 0..4u8 {
            expert_data[e as usize * 200] = e + 1;
        }
        let tensors = vec![TensorOut {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![200],
            ty: GgmlType::F32,
            data: expert_data,
        }];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-session-preload-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mut session = Session::open(&path, 10_000, 0).unwrap();
        assert_eq!(session.plan().file.decision.mode, ExpertMode::Preload);
        assert_eq!(session.preload_routed_experts().unwrap(), 4);
        assert_eq!(session.expert_cache().read_count(), 4);
        assert_eq!(session.preload_routed_experts().unwrap(), 0);
        assert_eq!(session.expert_cache().read_count(), 4);
        let byte = session
            .with_expert(
                ExpertKey {
                    layer: 0,
                    expert: 1,
                },
                |buf| Ok(buf[0]),
            )
            .unwrap();
        assert_eq!(byte, 2);
        assert_eq!(session.expert_cache().read_count(), 4);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn session_gather_reuses_row_cache() {
        let mut rows = vec![0u8; 64];
        for r in 0..4u8 {
            rows[r as usize * 16] = r;
        }
        let tensors = vec![TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![4, 4],
            ty: GgmlType::F32,
            data: rows,
        }];
        let bytes = write_gguf(&[], &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-session-gather-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mut session = Session::open(&path, 10_000, 0).unwrap();
        let mut buf = [0u8; 16];
        let moved = session
            .gather_tensor_rows("token_embd.weight", &[2], &mut buf)
            .unwrap();
        assert_eq!(moved, 16);
        assert_eq!(buf[0], 2);
        let table = session.gather_plan("token_embd.weight").unwrap();
        assert_eq!(table.row_bytes(), 16);
        assert_eq!(table.ty(), GgmlType::F32);
        assert!(session.gather_rows(table, &[4], &mut buf).is_err());
        buf.fill(0);
        let moved_again = session.gather_rows(table, &[2], &mut buf).unwrap();
        assert_eq!(buf[0], 2);
        assert_eq!(moved_again, 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn session_rejects_when_resident_overflows_ram() {
        let tensors = vec![TensorOut {
            name: "output.weight".into(),
            dims: vec![500],
            ty: GgmlType::F32,
            data: vec![0; 2000],
        }];
        let bytes = write_gguf(&[], &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-session-ram-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let out = Session::open(&path, 1000, 0);
        let _ = std::fs::remove_file(&path);
        assert!(matches!(out, Err(SessionError::CannotRun { .. })));
    }
}
