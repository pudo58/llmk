//! Đọc expert và hàng tensor của `Session`: một expert, nhiều expert, luồng theo lô, gom hàng.

use super::*;
use crate::cache::{LazySlots, RandomRead};
use llmk_consts::engine::io::{SPLIT_FROM, SPLIT_PIECE, SPLIT_READS, SPLIT_TEAMS};

impl GatherPlan {
    /// Bắt đầu đọc trước mọi hàng của các đoạn `parts` mà cache hàng chưa có. `None` thì cứ gom như
    /// thường.
    pub fn read_ahead(self, session: &mut Session, parts: &[Vec<u32>]) -> Option<RowAhead> {
        let threads = llmk_env::GPU_PLE_READ.parse::<usize>().unwrap_or(48);
        let hush = session.expert_cache.hush();
        let reader = session.expert_cache.reader();
        let threads = threads.min(256);
        RowAhead::start(reader, &session.row_cache, self, parts, threads, hush)
    }

    /// Đọc hàng trên luồng phụ trong lúc luồng gọi dùng expert và resident. `ahead` là lượt đọc
    /// trước và số thứ tự đoạn của `rows` trong nó.
    /// work không được dùng cache hàng vì cache đang đi cùng nhóm đọc.
    pub fn gather_while<R>(
        self,
        session: &mut Session,
        rows: &[u32],
        dst: &mut [u8],
        ahead: Option<(&RowAhead, usize)>,
        work: impl FnOnce(&mut Session) -> R,
    ) -> Result<(u64, R), SessionError> {
        if rows.iter().any(|&row| u64::from(row) >= self.rows) {
            return Err(SessionError::ExpertLayout(
                llmk_env::tr!("hàng vượt kích thước bảng", "row exceeds the table size").into(),
            ));
        }
        let Ok(mut reader) = session.expert_cache.reader_mut().reopen_buffered() else {
            return Ok((session.gather_rows(self, rows, dst)?, work(session)));
        };
        let mut cache = std::mem::replace(&mut session.row_cache, RowCache::new(0));
        let mut pool = session.row_pool.take();
        // Có lượt đọc trước thì chính nó đã giữ chỗ.
        let hush = session.expert_cache.hush().filter(|_| ahead.is_none());
        let result = std::thread::scope(|scope| {
            let read = std::thread::Builder::new().spawn_scoped(scope, || {
                let _hush = hush;
                gather_rows_cached_by(
                    &mut cache,
                    self.base,
                    self.row_bytes as u64,
                    rows,
                    dst,
                    |pos, buf| match ahead {
                        Some((ahead, part)) => ahead.fill(part, &mut reader, pos, buf),
                        None => read_rows(&mut reader, &mut pool, pos, buf),
                    },
                )
            })?;
            let output = work(session);
            let bytes = read.join().map_err(|_| {
                SessionError::ExpertLayout(
                    llmk_env::tr!("luồng gom hàng dừng", "row gather thread stopped").into(),
                )
            })??;
            Ok((bytes, output))
        });
        session.row_cache = cache;
        session.row_pool = pool;
        result
    }
}

impl Session {
    /// Giữ expert trong cache, gọi `f` với byte đã nạp, rồi nhả slot.
    pub fn with_expert<R>(
        &mut self,
        key: ExpertKey,
        f: impl FnOnce(&[u8]) -> Result<R, SessionError>,
    ) -> Result<R, SessionError> {
        let catalog = self.catalog.as_ref().ok_or_else(|| {
            SessionError::ExpertLayout(
                llmk_env::tr!(
                    "model không có expert routed để cache",
                    "model has no routed experts to cache"
                )
                .into(),
            )
        })?;
        let len = catalog.slot_bytes();
        let slot = self.expert_cache.acquire_fill(key, len, |reader, buf| {
            catalog.read_expert(reader, key, buf)
        })?;
        let out = self
            .expert_cache
            .bytes(slot)
            .map_err(SessionError::from)
            .and_then(f);
        // Nhả slot cả khi `f` lỗi, nếu không slot bị giữ tới hết phiên.
        let freed = self.expert_cache.release(slot);
        let out = out?;
        freed?;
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
            SessionError::ExpertLayout(
                llmk_env::tr!(
                    "model không có expert routed để cache",
                    "model has no routed experts to cache"
                )
                .into(),
            )
        })?;
        let len = catalog.slot_bytes();
        self.expert_cache.want(keys);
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
    /// Slot, thứ tự LRU và byte giống hệt `with_experts`. Các expert `idle` không được đọc trước, chỉ đọc khi `f` hỏi
    /// byte: card đang giữ bản duy nhất của chúng. Expert `idle` không có trong cache thì không giữ chỗ (`late_stream`).
    pub fn with_experts_stream<R>(
        &mut self,
        keys: &[ExpertKey],
        idle: &[ExpertKey],
        f: impl FnOnce(&ExpertStream<'_>) -> Result<R, SessionError>,
    ) -> Result<R, SessionError> {
        if late_stream::takes(self, keys, idle) {
            return late_stream::stream(self, keys, idle, f);
        }
        let par = FileReader::par_reads();
        let distinct = {
            let mut seen = std::collections::HashSet::with_capacity(keys.len());
            keys.iter().all(|k| seen.insert(*k))
        };
        if par < 2 || (keys.len() < 2 && idle.is_empty()) || !distinct {
            return self.with_experts(keys, |blobs| f(&ExpertStream::ready(blobs)));
        }
        let catalog = self.catalog.as_ref().ok_or_else(|| {
            SessionError::ExpertLayout(
                llmk_env::tr!(
                    "model không có expert routed để cache",
                    "model has no routed experts to cache"
                )
                .into(),
            )
        })?;
        let len = catalog.slot_bytes();
        let big = len >= SPLIT_FROM;
        if idle.is_empty() {
            self.expert_cache.want(keys);
        } else {
            let idle: std::collections::HashSet<_> = idle.iter().collect();
            let need: Vec<_> = keys.iter().filter(|k| !idle.contains(k)).copied().collect();
            self.expert_cache.want(&need);
        }
        let mut pool = self
            .expert_cache
            .reader_mut()
            .take_workers(if big { SPLIT_READS * SPLIT_TEAMS } else { par })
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
        let (gap, run) = read_gap_run();
        let missed: Vec<ExpertKey> = bufs.iter().map(|b| b.0).collect();
        let (ord, runs) = read_runs(&missed, gap, run);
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
        let direct: Vec<Option<Held<'_>>> = batch
            .slots
            .iter()
            .enumerate()
            .map(|(i, &slot)| {
                if miss_of[i].is_none() {
                    self.expert_cache.blob(slot).map(Held::Slot)
                } else {
                    None
                }
            })
            .collect();
        let threads = if big { 1 } else { par.min(runs.len()) };
        let start = std::time::Instant::now();
        let result = {
            let (jobs, cells, sync, next, io_ns) = (&jobs, &cells, &sync, &next, &io_ns);
            std::thread::scope(|scope| {
                if big {
                    for team in pool.chunks_mut(SPLIT_READS).take(jobs.len()) {
                        scope.spawn(move || {
                            while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                                if sync.failed() {
                                    break;
                                }
                                let job = std::mem::take(
                                    &mut *job.lock().unwrap_or_else(|e| e.into_inner()),
                                );
                                read_big(catalog, team, job, cells, sync);
                            }
                            let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            io_ns.fetch_max(ns, Ordering::Relaxed);
                        });
                    }
                    return f(&stream_of(direct, miss_of, cells, order, sync));
                }
                for reader in pool.iter_mut().take(threads) {
                    scope.spawn(move || {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= jobs.len() || sync.failed() {
                                break;
                            }
                            let job = std::mem::take(
                                &mut *jobs[i].lock().unwrap_or_else(|e| e.into_inner()),
                            );
                            read_run(catalog, reader, job, (gap, run), cells, sync);
                            let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            io_ns.fetch_max(ns, Ordering::Relaxed);
                        }
                    });
                }
                f(&stream_of(direct, miss_of, cells, order, sync))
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
        let tensor = self.tensor_named(name)?.ok_or_else(|| {
            SessionError::ExpertLayout(llmk_env::text!(
                "không thấy tensor {name}",
                "tensor {name} not found"
            ))
        })?;
        match tensor.class {
            TensorClass::Gather | TensorClass::Ngram => {}
            _ => {
                return Err(SessionError::ExpertLayout(llmk_env::text!(
                    "tensor {} không phải gather/ngram",
                    "tensor {} is not gather/ngram",
                    tensor.name
                )));
            }
        }
        let axis = tensor
            .dims
            .last()
            .copied()
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                SessionError::ExpertLayout(
                    llmk_env::tr!(
                        "tensor không có chiều gather",
                        "tensor has no gather dimension"
                    )
                    .into(),
                )
            })?;
        let row_bytes = tensor.nbytes.checked_div(axis).ok_or_else(|| {
            SessionError::ExpertLayout(
                llmk_env::tr!(
                    "kích thước hàng không nguyên",
                    "row size is not a whole number"
                )
                .into(),
            )
        })?;
        let base = self
            .index
            .data_start
            .checked_add(tensor.offset)
            .ok_or_else(|| {
                SessionError::ExpertLayout(
                    llmk_env::tr!("offset tensor tràn", "tensor offset overflow").into(),
                )
            })?;
        if !tensor.nbytes.is_multiple_of(axis) || row_bytes == 0 {
            return Err(SessionError::ExpertLayout(llmk_env::text!(
                "kích thước hàng {name} không hợp lệ",
                "invalid row size for {name}"
            )));
        }
        Ok(GatherPlan {
            base,
            rows: axis,
            row_bytes: usize::try_from(row_bytes).map_err(|_| {
                SessionError::ExpertLayout(llmk_env::tr!("hàng quá lớn", "row is too large").into())
            })?,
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
                llmk_env::tr!("hàng vượt kích thước bảng", "row exceeds the table size").into(),
            ));
        }
        let _hush = self.expert_cache.hush();
        let reader = self.expert_cache.reader_mut();
        let pool = &mut self.row_pool;
        let moved = gather_rows_cached_by(
            &mut self.row_cache,
            table.base,
            table.row_bytes as u64,
            row_indices,
            dst,
            |positions, buf| read_rows(reader, pool, positions, buf),
        )?;
        Ok(moved)
    }
}

/// Xếp expert trượt theo (lớp, ID) rồi gộp thành các lần đọc như `read_sorted`: hở tối đa `gap` ID,
/// dài tối đa `run` ID. Trả chỉ số đã xếp và chỉ số trong từng lần đọc.
fn read_runs(keys: &[ExpertKey], gap: u32, run: u32) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut ord: Vec<usize> = (0..keys.len()).collect();
    ord.sort_by_key(|&m| keys[m]);
    let mut runs: Vec<Vec<usize>> = Vec::new();
    for &m in &ord {
        let key = keys[m];
        let join = runs.last().is_some_and(|r: &Vec<usize>| {
            let (first, prev) = (keys[r[0]], keys[r[r.len() - 1]]);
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
    (ord, runs)
}

fn stream_of<'a>(
    direct: Vec<Option<Held<'a>>>,
    miss: Vec<Option<usize>>,
    cells: &'a [OnceLock<Vec<u8>>],
    order: Vec<usize>,
    sync: &'a StreamSync,
) -> ExpertStream<'a> {
    ExpertStream {
        direct,
        miss,
        cells,
        order,
        sync,
        pending: None,
        late: None,
    }
}

/// Đọc từng expert của `job`, mỗi expert chia cho mọi reader, rồi báo cho bên đợi.
fn read_big(
    catalog: &ExpertCatalog,
    readers: &mut [FileReader],
    job: RunJob,
    cells: &[OnceLock<Vec<u8>>],
    sync: &StreamSync,
) {
    let len = catalog.slot_bytes();
    for (m, key, mut data) in job {
        if data.capacity() < len {
            // Vùng mới lấy trang nhớ khi được ghi vào, không ghi số 0 trước.
            data = vec![0; len];
        }
        data.resize(len, 0);
        let read = catalog
            .split(key, &mut data, SPLIT_PIECE)
            .and_then(|pieces| read_split(readers, pieces));
        match read {
            Ok(()) => {
                let _ = cells[m].set(data);
                sync.notify(None);
            }
            Err(err) => return sync.notify(Some(err.to_string())),
        }
    }
}

/// Đọc các đoạn, mỗi reader một luồng, luồng rảnh lấy đoạn kế.
fn read_split(readers: &mut [FileReader], pieces: Vec<(u64, &mut [u8])>) -> Result<(), CacheError> {
    let queue = Mutex::new(pieces.into_iter());
    let next = || queue.lock().unwrap_or_else(|e| e.into_inner()).next();
    let work = |reader: &mut FileReader| {
        while let Some((offset, dst)) = next() {
            reader.read_at(offset, dst)?;
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let threads: Vec<_> = readers
            .iter_mut()
            .map(|reader| scope.spawn(|| work(reader)))
            .collect();
        let dead = || {
            Err(CacheError::Io(
                llmk_env::tr!(
                    "luồng đọc expert dừng bất thường",
                    "expert reader thread stopped unexpectedly"
                )
                .into(),
            ))
        };
        let done = threads
            .into_iter()
            .map(|t| t.join().unwrap_or_else(|_| dead()));
        done.fold(Ok(()), Result::and)
    })
}

/// Một lần đọc của luồng đọc: đưa từng expert vào ô của nó trong `cells` rồi báo cho bên đợi.
fn read_run(
    catalog: &ExpertCatalog,
    reader: &mut FileReader,
    mut job: RunJob,
    (gap, run): (u32, u32),
    cells: &[OnceLock<Vec<u8>>],
    sync: &StreamSync,
) {
    let mut pairs: Vec<(ExpertKey, Vec<u8>)> = job
        .iter_mut()
        .map(|(_, k, v)| (*k, std::mem::take(v)))
        .collect();
    let mut refs: Vec<&mut (ExpertKey, Vec<u8>)> = pairs.iter_mut().collect();
    let read = catalog.read_sorted(reader, &mut refs, gap, run);
    drop(refs);
    match read {
        Ok(()) => {
            for ((m, _, _), (_, data)) in job.iter().zip(pairs) {
                let _ = cells[*m].set(data);
            }
            sync.notify(None);
        }
        Err(err) => sync.notify(Some(err.to_string())),
    }
}
