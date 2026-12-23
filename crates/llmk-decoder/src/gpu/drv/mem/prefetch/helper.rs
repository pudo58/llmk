//! Thân luồng chép phụ: nhận từng lô lệnh, chép qua vòng buffer ghim (nguồn chưa ghim) hoặc DMA
//! thẳng, ghi event sau mỗi lệnh cần đợi.

use super::*;
use llmk_consts::decoder::gpu::drv::mem::{PINNED_GROUP_BYTES, PINNED_GROUPS};

/// Các hàm CUDA luồng phụ dùng, chép từ `Api`.
#[derive(Clone, Copy)]
pub(super) struct HelperApi {
    set_current: unsafe extern "system" fn(*mut c_void) -> i32,
    htod_async: unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> i32,
    event_create: unsafe extern "system" fn(*mut *mut c_void, u32) -> i32,
    event_destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    event_record: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    event_sync: unsafe extern "system" fn(*mut c_void) -> i32,
    wait_event: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> i32,
    host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize) -> i32,
    host_free: unsafe extern "system" fn(*mut c_void) -> i32,
}

impl HelperApi {
    pub(super) fn of(api: &Api) -> Self {
        Self {
            set_current: api.set_current,
            htod_async: api.htod_async,
            event_create: api.event_create,
            event_destroy: api.event_destroy,
            event_record: api.event_record,
            event_sync: api.event_sync,
            wait_event: api.stream_wait_event,
            host_alloc: api.host_alloc,
            host_free: api.host_free,
        }
    }
}

/// Vòng event của luồng phụ: mỗi ô là một lệnh (hoặc một cụm lệnh) đang chờ trên stream. Ô của
/// lệnh từ RAM chưa ghim có thêm buffer ghim trung gian.
struct Ring {
    bufs: Vec<(usize, usize)>,
    events: Vec<usize>,
    used: Vec<bool>,
    at: usize,
}

impl Ring {
    fn new(api: &HelperApi, n: usize) -> Result<Self, i32> {
        let mut ring = Self {
            bufs: vec![(0, 0); n],
            events: vec![0; n],
            used: vec![false; n],
            at: 0,
        };
        for event in &mut ring.events {
            let mut e: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
            ok(unsafe { (api.event_create)(&mut e, 2) })?;
            *event = e as usize;
        }
        Ok(ring)
    }

    /// Ô kế tiếp, sau khi lệnh lần trước của nó đã xong.
    fn take(&mut self, api: &HelperApi) -> Result<usize, i32> {
        let i = self.at % self.events.len();
        self.at += 1;
        if self.used[i] {
            // SAFETY: event do luồng này tạo và đã ghi trên stream ở lần dùng ô trước.
            ok(unsafe { (api.event_sync)(self.events[i] as *mut c_void) })?;
            self.used[i] = false;
        }
        Ok(i)
    }

    /// Ghi event của ô `i` sau mọi lệnh đã xếp.
    fn mark(&mut self, api: &HelperApi, i: usize, stream: usize) -> Result<(), i32> {
        // SAFETY: event và stream thuộc context hiện tại.
        ok(unsafe { (api.event_record)(self.events[i] as *mut c_void, stream as *mut c_void) })?;
        self.used[i] = true;
        Ok(())
    }

    fn release(&mut self, api: &HelperApi) {
        for i in 0..self.events.len() {
            // SAFETY: event và buffer do luồng này tạo; đợi DMA đọc buffer xong rồi mới trả.
            unsafe {
                if self.used[i] {
                    (api.event_sync)(self.events[i] as *mut c_void);
                }
                if self.events[i] != 0 {
                    (api.event_destroy)(self.events[i] as *mut c_void);
                }
                if self.bufs[i].0 != 0 {
                    (api.host_free)(self.bufs[i].0 as *mut c_void);
                }
            }
        }
    }
}

fn ok(code: i32) -> Result<(), i32> {
    if code == 0 { Ok(()) } else { Err(code) }
}

pub(super) fn helper(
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
    // SAFETY: ctx là primary context đã retain; `Device` chỉ release sau khi join luồng này.
    let mut rings = ok(unsafe { (api.set_current)(ctx as *mut c_void) })
        .and_then(|()| Ok([Ring::new(&api, ring_n)?, Ring::new(&api, PINNED_GROUPS)?]));
    let pool = llmk_cpu::WorkerPool::new(llmk_consts::decoder::gpu::drv::mem::STAGE_THREADS);
    for batch in jobs {
        let result = match &mut rings {
            Err(code) => Err(*code),
            Ok(rings) => run_batch(&api, stream, finish, &batch, rings, &pool, &progress),
        };
        if result.is_err() {
            publish(&progress, |p| p.failed = true);
        }
        if done.send(result).is_err() {
            break;
        }
    }
    for ring in rings.iter_mut().flatten() {
        ring.release(&api);
    }
}

/// Chép lô `batch` theo thứ tự. Nguồn chưa ghim đi qua buffer của `staged`. Nguồn đã ghim thì DMA
/// đọc thẳng: event chỉ ghi sau mỗi cụm `PINNED_GROUP_BYTES`, vì mỗi lần gọi driver tranh khoá với
/// luồng đang xếp kernel, và hàng chờ sâu thì card không phải đợi luồng này thức dậy.
fn run_batch(
    api: &HelperApi,
    stream: usize,
    finish: usize,
    batch: &[Job],
    [staged, pinned]: &mut [Ring; 2],
    pool: &llmk_cpu::WorkerPool,
    progress: &Shared,
) -> Result<(), i32> {
    let mut group: Option<(usize, usize)> = None;
    let mut unseen = 0usize;
    for (k, job) in batch.iter().enumerate() {
        for event in job.before.into_iter().filter(|&e| e != 0) {
            // SAFETY: luồng chính đã ghi event trước khi giao lô; event và stream cùng context.
            ok(unsafe { (api.wait_event)(stream as *mut c_void, event as *mut c_void, 0) })?;
        }
        let (slot, src) = if job.pinned {
            let (slot, _) = match group {
                Some(open) => open,
                None => *group.insert((pinned.take(api)?, 0)),
            };
            (slot, job.src)
        } else {
            let slot = staged.take(api)?;
            (slot, stage(api, &mut staged.bufs[slot], job, pool)?)
        };
        // SAFETY: `dst` nằm trong vùng chép trước hoặc ô cache đã cấp; nguồn là buffer ghim của ô
        // vòng (sống tới khi event của ô xong) hoặc vùng đã ghim mà caller giữ tới khi DMA xong.
        ok(unsafe {
            (api.htod_async)(
                job.dst,
                src as *const c_void,
                job.len,
                stream as *mut c_void,
            )
        })?;
        if let Some((_, bytes)) = group.as_mut().filter(|_| job.pinned) {
            *bytes += job.len;
            if *bytes >= PINNED_GROUP_BYTES || k + 1 == batch.len() {
                pinned.mark(api, slot, stream)?;
                group = None;
            }
        } else {
            staged.mark(api, slot, stream)?;
        }
        if job.mark != 0 {
            // SAFETY: event do `Device` tạo trong cùng context, chỉ ghi lại sau khi lô này xong.
            ok(unsafe { (api.event_record)(job.mark as *mut c_void, stream as *mut c_void) })?;
        }
        // Lô nạp thẳng chỉ có người đợi ở lệnh cuối mỗi lớp.
        unseen += 1;
        if job.track || job.mark != 0 {
            publish(progress, |p| {
                if job.track {
                    p.queued = k + 1;
                } else {
                    p.direct += unseen;
                }
            });
            unseen = 0;
        }
    }
    if let Some((slot, _)) = group {
        pinned.mark(api, slot, stream)?;
    }
    // SAFETY: event và stream thuộc context hiện tại.
    ok(unsafe { (api.event_record)(finish as *mut c_void, stream as *mut c_void) })
}

/// Chép nguồn chưa ghim của `job` vào buffer ghim `buf` (lớn thêm khi thiếu), trả địa chỉ buffer.
fn stage(
    api: &HelperApi,
    buf: &mut (usize, usize),
    job: &Job,
    pool: &llmk_cpu::WorkerPool,
) -> Result<usize, i32> {
    if buf.1 < job.len {
        if buf.0 != 0 {
            // SAFETY: buffer do luồng này cấp; DMA cũ của ô đã xong (`Ring::take`).
            unsafe { (api.host_free)(buf.0 as *mut c_void) };
            *buf = (0, 0);
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: context current trên luồng này.
        ok(unsafe { (api.host_alloc)(&mut p, job.len) })?;
        *buf = (p as usize, job.len);
    }
    fill(job.src, buf.0, job.len, pool);
    Ok(buf.0)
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
