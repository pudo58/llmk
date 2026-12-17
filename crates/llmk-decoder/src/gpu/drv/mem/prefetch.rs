//! Chép trước expert trên luồng phụ: DMA lên card chạy trong lúc card tính attention lớp kế.
//!
//! Byte được chép vào một vùng VRAM riêng, ngoài cache expert, nên sổ cache (ô, nạn nhân, dấu
//! LRU) không đổi. Khi MoE nạp một expert đã chép trước vào ô của nó, lệnh chép đi từ vùng này
//! (device → device) thay vì từ RAM. Luồng phụ giữ tối đa vài lệnh đang chờ trên stream riêng,
//! để lệnh chép nhỏ của stream tính không phải xếp sau cả lớp expert.
//!
//! Mỗi expert có event riêng: lệnh chép vào ô chỉ đợi DMA của chính expert đó, không đợi cả lô.

use super::*;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, mpsc};

/// Một lệnh chép của luồng phụ: `len` byte từ host `src` lên `dst` trong vùng chép trước.
/// `pinned`: nguồn đã ghim bằng `pin_hosts`, DMA đọc thẳng. `mark`: event ghi sau DMA của lệnh.
/// `track`: ghi tiến độ cho `prefetch_take`; lô nạp sẵn không ghi, giữ tiến độ của lô trước.
#[derive(Clone, Copy)]
struct Job {
    dst: u64,
    src: usize,
    len: usize,
    pinned: bool,
    mark: usize,
    track: bool,
}

mod direct;
pub(crate) use direct::PrewarmOps;

/// Tiến độ lô đang chạy: số lệnh đầu lô đã xếp lên stream (event của chúng đã ghi), và cờ lỗi.
#[derive(Default)]
struct Progress {
    queued: usize,
    failed: bool,
}

type Shared = Arc<(Mutex<Progress>, Condvar)>;

/// Đặt tiến độ rồi đánh thức mọi lần đợi.
fn publish(shared: &Shared, f: impl FnOnce(&mut Progress)) {
    let (lock, cvar) = &**shared;
    f(&mut lock.lock().unwrap_or_else(|e| e.into_inner()));
    cvar.notify_all();
}

/// Các hàm CUDA luồng phụ dùng, chép từ `Api`.
#[derive(Clone, Copy)]
struct HelperApi {
    set_current: unsafe extern "system" fn(*mut c_void) -> i32,
    htod_async: unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> i32,
    event_create: unsafe extern "system" fn(*mut *mut c_void, u32) -> i32,
    event_destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    event_record: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    event_sync: unsafe extern "system" fn(*mut c_void) -> i32,
    host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize) -> i32,
    host_free: unsafe extern "system" fn(*mut c_void) -> i32,
}

impl HelperApi {
    fn of(api: &Api) -> Self {
        Self {
            set_current: api.set_current,
            htod_async: api.htod_async,
            event_create: api.event_create,
            event_destroy: api.event_destroy,
            event_record: api.event_record,
            event_sync: api.event_sync,
            host_alloc: api.host_alloc,
            host_free: api.host_free,
        }
    }
}

/// Luồng phụ và stream, event của nó. Do `Device` giữ, huỷ trong `prefetch_shutdown`.
pub(crate) struct Prefetcher {
    jobs: Option<mpsc::Sender<Vec<Job>>>,
    done: mpsc::Receiver<Result<(), i32>>,
    thread: Option<std::thread::JoinHandle<()>>,
    stream: usize,
    /// Ghi trên `stream` sau lệnh chép cuối của mỗi lô.
    finish: usize,
    /// Ghi trên stream chép ở mỗi lần giao lô: lô mới chỉ ghi đè vùng sau mọi lệnh đọc vùng
    /// đã xếp trước đó.
    retire: usize,
    busy: bool,
    /// Vùng VRAM chứa expert chép trước và dung lượng của nó.
    area: u64,
    area_len: usize,
    /// Expert của lô gần nhất: thẻ → (địa chỉ trong vùng, số byte, thứ tự trong lô).
    staged: HashMap<u64, (u64, usize, usize)>,
    /// Event của từng lệnh trong lô, dùng lại giữa các lô.
    marks: Vec<usize>,
    progress: Shared,
}

/// Vòng buffer ghim của luồng phụ: mỗi ô một lệnh chép đang chờ trên stream.
struct Ring {
    bufs: Vec<(usize, usize)>,
    events: Vec<usize>,
    used: Vec<bool>,
    at: usize,
}

fn helper(
    api: HelperApi,
    ctx: usize,
    stream: usize,
    finish: usize,
    jobs: mpsc::Receiver<Vec<Job>>,
    done: mpsc::Sender<Result<(), i32>>,
    progress: Shared,
) {
    let ring_n = llmk_env::GPU_PREFETCH_RING
        .parse::<usize>()
        .unwrap_or(4)
        .clamp(2, 16);
    let mut ring = Ring {
        bufs: vec![(0, 0); ring_n],
        events: vec![0; ring_n],
        used: vec![false; ring_n],
        at: 0,
    };
    // SAFETY: ctx là primary context đã retain; `Device` chỉ release sau khi join luồng này.
    let mut code = unsafe { (api.set_current)(ctx as *mut c_void) };
    for event in ring.events.iter_mut() {
        if code == 0 {
            let mut e: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
            code = unsafe { (api.event_create)(&mut e, 2) };
            *event = e as usize;
        }
    }
    let threads = llmk_env::GPU_STAGE_THREADS
        .parse::<usize>()
        .unwrap_or(4)
        .clamp(1, 8);
    let pool = llmk_cpu::WorkerPool::new(threads);
    for batch in jobs {
        let result = if code != 0 {
            Err(code)
        } else {
            run_batch(&api, stream, finish, &batch, &mut ring, &pool, &progress)
        };
        if result.is_err() {
            publish(&progress, |p| p.failed = true);
        }
        if done.send(result).is_err() {
            break;
        }
    }
    for i in 0..ring.bufs.len() {
        // SAFETY: event và buffer do luồng này tạo; đợi DMA đọc buffer xong rồi mới trả.
        unsafe {
            if ring.used[i] {
                (api.event_sync)(ring.events[i] as *mut c_void);
            }
            if ring.events[i] != 0 {
                (api.event_destroy)(ring.events[i] as *mut c_void);
            }
            if ring.bufs[i].0 != 0 {
                (api.host_free)(ring.bufs[i].0 as *mut c_void);
            }
        }
    }
}

fn run_batch(
    api: &HelperApi,
    stream: usize,
    finish: usize,
    batch: &[Job],
    ring: &mut Ring,
    pool: &llmk_cpu::WorkerPool,
    progress: &Shared,
) -> Result<(), i32> {
    let ok = |code: i32| if code == 0 { Ok(()) } else { Err(code) };
    for (k, job) in batch.iter().enumerate() {
        let i = ring.at % ring.bufs.len();
        ring.at += 1;
        if ring.used[i] {
            // SAFETY: event do luồng này tạo và đã ghi trên `stream` ở lần dùng ô trước.
            ok(unsafe { (api.event_sync)(ring.events[i] as *mut c_void) })?;
            ring.used[i] = false;
        }
        let src = if job.pinned {
            job.src
        } else {
            if ring.bufs[i].1 < job.len {
                if ring.bufs[i].0 != 0 {
                    // SAFETY: buffer do luồng này cấp; DMA cũ của ô đã xong phía trên.
                    unsafe { (api.host_free)(ring.bufs[i].0 as *mut c_void) };
                    ring.bufs[i] = (0, 0);
                }
                let mut p: *mut c_void = std::ptr::null_mut();
                // SAFETY: context current trên luồng này.
                ok(unsafe { (api.host_alloc)(&mut p, job.len) })?;
                ring.bufs[i] = (p as usize, job.len);
            }
            fill(job.src, ring.bufs[i].0, job.len, pool);
            ring.bufs[i].0
        };
        // SAFETY: `dst` nằm trong vùng chép trước; nguồn là buffer ghim của ô vòng (sống tới
        // khi event của ô xong) hoặc vùng đã ghim mà caller giữ tới `prefetch_join`.
        ok(unsafe {
            (api.htod_async)(
                job.dst,
                src as *const c_void,
                job.len,
                stream as *mut c_void,
            )
        })?;
        // SAFETY: event và stream thuộc context hiện tại.
        ok(unsafe { (api.event_record)(ring.events[i] as *mut c_void, stream as *mut c_void) })?;
        ring.used[i] = true;
        // SAFETY: event do `Device` tạo trong cùng context, chỉ ghi lại sau khi lô này xong.
        ok(unsafe { (api.event_record)(job.mark as *mut c_void, stream as *mut c_void) })?;
        if job.track {
            publish(progress, |p| p.queued = k + 1);
        }
    }
    // SAFETY: event và stream thuộc context hiện tại.
    ok(unsafe { (api.event_record)(finish as *mut c_void, stream as *mut c_void) })
}

/// Chép `len` byte từ `src` vào buffer ghim `dst` bằng ghi bỏ qua cache, chia cho `pool`.
fn fill(src: usize, dst: usize, len: usize, pool: &llmk_cpu::WorkerPool) {
    const CHUNK: usize = 128 * 1024;
    let (s, d) = (StagePtr(src as *mut u8), StagePtr(dst as *mut u8));
    let part = |start: usize, end: usize| {
        let from = start * CHUNK;
        let to = (end * CHUNK).min(len);
        // SAFETY: nguồn sống tới `prefetch_join` (caller giữ slot RAM), buffer đích đủ `len`
        // byte và DMA cũ của nó đã xong; các khúc không chồng.
        unsafe { llmk_cpu::copy_stream(s.get().add(from), d.get().add(from), to - from) };
    };
    pool.install(|| llmk_cpu::parallel_for(len.div_ceil(CHUNK), &part));
}

pub(crate) trait PrefetchOps {
    /// Giao cho luồng phụ việc chép `srcs` (thẻ, nguồn host) vào vùng chép trước. Lô cũ bị
    /// bỏ. Thiếu VRAM cho vùng thì không chép gì và trả 0; không bao giờ đẩy expert khỏi cache.
    /// Trả số expert đã giao.
    ///
    /// Caller giữ mọi nguồn sống tới `prefetch_join`.
    fn prefetch_kick(&mut self, srcs: &[(u64, &[u8])]) -> Result<usize, GpuError>;

    /// Đợi luồng phụ xếp xong lô đang chạy. Sau khi hàm trả về, caller được thả nguồn. DMA của
    /// lô có thể chưa xong: lệnh đọc vùng đợi event riêng của expert (`prefetch_take`).
    fn prefetch_join(&mut self) -> Result<(), GpuError>;

    /// Expert `tag` có trong lô gần nhất và đủ `len` byte: đợi luồng phụ xếp DMA của nó, cho
    /// stream chép đợi event của DMA đó, xếp lệnh chép từ vùng sang `dst` cùng mốc và event như
    /// `upload_queued`, rồi trả `true`.
    fn prefetch_take(&mut self, tag: u64, dst: u64, len: usize) -> Result<bool, GpuError>;

    /// Bỏ lô và trả vùng chép trước, sau khi mọi lệnh đọc vùng xong.
    fn prefetch_release(&mut self) -> Result<(), GpuError>;

    /// Đợi mọi lệnh đọc vùng (stream chép) và mọi DMA vào vùng (stream phụ) xong. Caller đã
    /// join lô.
    fn prefetch_drain(&mut self) -> Result<(), GpuError>;

    /// Dừng luồng phụ và huỷ stream, event, vùng của nó. Gọi khi huỷ `Device`.
    fn prefetch_shutdown(&mut self);
}

impl PrefetchOps for Device {
    fn prefetch_kick(&mut self, srcs: &[(u64, &[u8])]) -> Result<usize, GpuError> {
        if srcs.is_empty() {
            return Ok(0);
        }
        self.bind()?;
        self.ensure_copy_stream()?;
        self.prefetch_join()?;
        if self.prefetcher.is_none() {
            let mut handles = [0usize; 3];
            for (k, h) in handles.iter_mut().enumerate() {
                let mut p: *mut c_void = std::ptr::null_mut();
                // SAFETY: context current. 1 = CU_STREAM_NON_BLOCKING, 2 = CU_EVENT_DISABLE_TIMING.
                let code = unsafe {
                    if k == 0 {
                        (self.api.stream_create)(&mut p, 1)
                    } else {
                        (self.api.event_create)(&mut p, 2)
                    }
                };
                self.check(code)?;
                *h = p as usize;
            }
            let [stream, finish, retire] = handles;
            let (tx, rx) = mpsc::channel();
            let (done_tx, done) = mpsc::channel();
            let api = HelperApi::of(&self.api);
            let ctx = self.ctx;
            let progress: Shared = Arc::default();
            let shared = progress.clone();
            let thread = std::thread::Builder::new()
                .name("llmk-prefetch".into())
                .spawn(move || helper(api, ctx, stream, finish, rx, done_tx, shared))
                .map_err(|err| GpuError::msg(format!("tạo luồng chép trước: {err}")))?;
            self.prefetcher = Some(Prefetcher {
                jobs: Some(tx),
                done,
                thread: Some(thread),
                stream,
                finish,
                retire,
                busy: false,
                area: 0,
                area_len: 0,
                staged: HashMap::new(),
                marks: Vec::new(),
                progress,
            });
        }
        while self
            .prefetcher
            .as_ref()
            .is_some_and(|p| p.marks.len() < srcs.len())
        {
            let mut e: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
            self.check(unsafe { (self.api.event_create)(&mut e, 2) })?;
            self.prefetcher
                .as_mut()
                .expect("vừa tạo")
                .marks
                .push(e as usize);
        }
        let mut offsets = Vec::with_capacity(srcs.len());
        let mut total = 0usize;
        for (_, src) in srcs {
            offsets.push(total);
            total += src.len().next_multiple_of(256);
        }
        let p = self.prefetcher.as_mut().expect("vừa tạo");
        p.staged.clear();
        if p.area_len < total {
            let old = std::mem::take(&mut p.area);
            p.area_len = 0;
            if old != 0 {
                // Lệnh chép từ vùng cũ chạy trên stream chép, DMA vào vùng trên stream phụ.
                self.prefetch_drain()?;
                self.free_ptr(old);
            }
            match self.alloc(total) {
                Ok(area) => {
                    let p = self.prefetcher.as_mut().expect("vừa tạo");
                    p.area = area;
                    p.area_len = total;
                }
                Err(err) if err.code == CUDA_OOM => return Ok(0),
                Err(err) => return Err(err),
            }
        }
        let p = self.prefetcher.as_ref().expect("vừa tạo");
        let (pstream, retire, area) = (p.stream as *mut c_void, p.retire as *mut c_void, p.area);
        let cstream = self.cstream as *mut c_void;
        // SAFETY: event và stream do context này tạo.
        self.check(unsafe { (self.api.event_record)(retire, cstream) })?;
        // SAFETY: như trên.
        self.check(unsafe { (self.api.stream_wait_event)(pstream, retire, 0) })?;
        let marks = &self.prefetcher.as_ref().expect("vừa tạo").marks;
        let jobs: Vec<Job> = srcs
            .iter()
            .zip(&offsets)
            .zip(marks)
            .map(|((&(_, src), &off), &mark)| {
                let at = src.as_ptr() as usize;
                Job {
                    dst: area + off as u64,
                    src: at,
                    len: src.len(),
                    pinned: self.host_pins.get(&at).is_some_and(|&len| len >= src.len()),
                    mark,
                    track: true,
                }
            })
            .collect();
        let p = self.prefetcher.as_mut().expect("vừa tạo");
        // Luồng phụ đang rảnh (đã join ở trên), nên đặt lại tiến độ trước khi giao lô là an toàn.
        publish(&p.progress, |q| *q = Progress::default());
        let sent = p.jobs.as_ref().is_some_and(|tx| tx.send(jobs).is_ok());
        if !sent {
            return Err(GpuError::msg("luồng chép trước đã dừng"));
        }
        p.busy = true;
        for (k, (&(tag, src), &off)) in srcs.iter().zip(&offsets).enumerate() {
            p.staged.insert(tag, (area + off as u64, src.len(), k));
        }
        Ok(srcs.len())
    }

    fn prefetch_join(&mut self) -> Result<(), GpuError> {
        let Some(p) = self.prefetcher.as_mut() else {
            return Ok(());
        };
        if !p.busy {
            return Ok(());
        }
        p.busy = false;
        let got = p.done.recv();
        let failed = match got {
            Ok(Ok(())) => None,
            Ok(Err(code)) => Some(GpuError::cuda(
                code,
                format!("chép trước expert lỗi {code}"),
            )),
            Err(_) => Some(GpuError::msg("luồng chép trước dừng")),
        };
        if let Some(err) = failed {
            p.staged.clear();
            return Err(err);
        }
        Ok(())
    }

    fn prefetch_take(&mut self, tag: u64, dst: u64, len: usize) -> Result<bool, GpuError> {
        let Some(p) = self.prefetcher.as_mut() else {
            return Ok(false);
        };
        let Some(&(src, have, k)) = p.staged.get(&tag) else {
            return Ok(false);
        };
        if have != len {
            return Ok(false);
        }
        p.staged.remove(&tag);
        let mark = p.marks[k];
        let failed = {
            let (lock, cvar) = &*p.progress;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            while q.queued <= k && !q.failed {
                q = cvar.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q.queued <= k
        };
        if failed {
            self.prefetch_join()?;
            return Err(GpuError::msg("chép trước dừng giữa lô"));
        }
        self.bind()?;
        let cstream = self.cstream as *mut c_void;
        // SAFETY: event do context này tạo, luồng phụ đã ghi nó sau DMA của expert này.
        self.check(unsafe { (self.api.stream_wait_event)(cstream, mark as *mut c_void, 0) })?;
        if !self.fence_frozen.get() {
            // SAFETY: event và hai stream do context này tạo.
            self.check(unsafe {
                (self.api.event_record)(
                    self.compute_done as *mut c_void,
                    self.stream as *mut c_void,
                )
            })?;
            // SAFETY: cstream và event compute_done do ensure_copy_stream tạo.
            self.check(unsafe {
                (self.api.stream_wait_event)(cstream, self.compute_done as *mut c_void, 0)
            })?;
        }
        // SAFETY: `src` nằm trong vùng chép trước, đã có byte sau lệnh đợi `mark` ở trên;
        // `dst` là ô device do sổ cache cấp.
        self.check(unsafe { (self.api.dtod_async)(dst, src, len, cstream) })?;
        // SAFETY: event copy_done và cstream do ensure_copy_stream tạo.
        self.check(unsafe { (self.api.event_record)(self.copy_done as *mut c_void, cstream) })?;
        self.copies_pending.set(true);
        self.copy_inflight.set(self.copy_inflight.get() + 1);
        Ok(true)
    }

    fn prefetch_release(&mut self) -> Result<(), GpuError> {
        let joined = self.prefetch_join();
        let Some(p) = self.prefetcher.as_mut() else {
            return joined;
        };
        p.staged.clear();
        let area = std::mem::take(&mut p.area);
        p.area_len = 0;
        if area != 0 {
            self.bind()?;
            self.prefetch_drain()?;
            self.free_ptr(area);
        }
        joined
    }

    fn prefetch_drain(&mut self) -> Result<(), GpuError> {
        self.copy_sync()?;
        let Some(p) = self.prefetcher.as_ref() else {
            return Ok(());
        };
        // SAFETY: stream do context này tạo; luồng phụ không xếp gì thêm khi không có lô.
        self.check(unsafe { (self.api.stream_sync)(p.stream as *mut c_void) })
    }

    fn prefetch_shutdown(&mut self) {
        let _ = self.prefetch_release();
        let Some(mut p) = self.prefetcher.take() else {
            return;
        };
        p.jobs = None;
        if let Some(thread) = p.thread.take() {
            let _ = thread.join();
        }
        // SAFETY: luồng phụ đã dừng; stream và event do context này tạo, huỷ đúng một lần.
        unsafe {
            (self.api.set_current)(self.ctx as *mut c_void);
            (self.api.stream_sync)(p.stream as *mut c_void);
            (self.api.stream_destroy)(p.stream as *mut c_void);
            (self.api.event_destroy)(p.finish as *mut c_void);
            (self.api.event_destroy)(p.retire as *mut c_void);
            for &mark in &p.marks {
                (self.api.event_destroy)(mark as *mut c_void);
            }
        }
    }
}
