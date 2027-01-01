//! Chép trước expert trên luồng phụ: DMA lên card chạy trong lúc card tính attention lớp kế.
//!
//! Byte được chép vào một vùng VRAM riêng, ngoài cache expert, nên sổ cache (ô, nạn nhân, dấu
//! LRU) không đổi. Khi MoE nạp một expert đã chép trước vào ô của nó, lệnh chép đi từ vùng này
//! (device → device) thay vì từ RAM. Luồng phụ giữ tối đa vài lệnh đang chờ trên stream riêng,
//! để lệnh chép nhỏ của stream tính không phải xếp sau cả lớp expert.
//!
//! Mỗi expert có event riêng: lệnh chép vào ô chỉ đợi DMA của chính expert đó, không đợi cả lô.

use super::*;
use llmk_consts::decoder::gpu::drv::mem::MERGE_BYTES;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, mpsc};

/// Một lệnh chép của luồng phụ: `len` byte từ host `src` lên `dst` trong vùng chép trước.
/// `pinned`: nguồn đã ghim bằng `pin_hosts`, DMA đọc thẳng. `mark`: event ghi sau DMA của lệnh.
/// `track`: ghi tiến độ cho `prefetch_take`; lô nạp thẳng (`direct`) ghi bộ đếm riêng.
/// `before`: hai event stream phụ phải đợi trước lệnh này (0 là không đợi).
#[derive(Clone, Copy)]
struct Job {
    dst: u64,
    src: usize,
    len: usize,
    pinned: bool,
    mark: usize,
    track: bool,
    before: [usize; 2],
}

mod helper;
use helper::{HelperApi, helper};
mod direct;
pub(crate) use direct::PrewarmOps;

/// Một expert cần chép, trước khi gộp: đích, nguồn, số byte, vùng ghim chứa nguồn. `first`: đích là
/// đầu một vùng cấp phát.
#[derive(Clone, Copy)]
struct Piece {
    dst: u64,
    src: usize,
    len: usize,
    region: Option<usize>,
    first: bool,
}

/// Gộp các expert liền nhau ở cả nguồn lẫn đích (cùng vùng ghim, hoặc cùng chưa ghim) thành lệnh
/// chép tối đa `max` byte. Hai khối cache có thể nằm sát nhau trên card, nhưng CUDA từ chối lệnh chép vắt
/// qua hai vùng cấp phát, nên expert đầu khối luôn mở lệnh mới. Mỗi lệnh ngắn hơn nhiều lần gọi driver thì card nhận byte đều hơn khi
/// luồng chính đang xếp kernel. Trả lệnh (`mark` để 0) và chỉ số lệnh của từng expert.
fn merge(pieces: &[Piece], max: usize) -> (Vec<Job>, Vec<usize>) {
    let mut jobs: Vec<Job> = Vec::new();
    let mut of = Vec::with_capacity(pieces.len());
    let mut region = None;
    for p in pieces {
        let joined = jobs.last_mut().is_some_and(|job| {
            let next = !p.first
                && region == p.region
                && job.src + job.len == p.src
                && job.dst + job.len as u64 == p.dst
                && job.len + p.len <= max;
            if next {
                job.len += p.len;
            }
            next
        });
        if !joined {
            jobs.push(Job {
                dst: p.dst,
                src: p.src,
                len: p.len,
                pinned: p.region.is_some(),
                mark: 0,
                track: true,
                before: [0; 2],
            });
            region = p.region;
        }
        of.push(jobs.len() - 1);
    }
    (jobs, of)
}

/// Tiến độ lô đang chạy: số lệnh đầu lô đã xếp lên stream (event của chúng đã ghi), và cờ lỗi.
/// `direct` đếm mọi lệnh nạp thẳng từ lúc tạo luồng phụ, không đặt lại.
#[derive(Default)]
struct Progress {
    queued: usize,
    direct: usize,
    failed: bool,
}

type Shared = Arc<(Mutex<Progress>, Condvar)>;

/// Đặt tiến độ rồi đánh thức mọi lần đợi.
fn publish(shared: &Shared, f: impl FnOnce(&mut Progress)) {
    let (lock, cvar) = &**shared;
    f(&mut lock.lock().unwrap_or_else(|e| e.into_inner()));
    cvar.notify_all();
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
    /// Số lô đã giao mà chưa nhận kết quả.
    busy: usize,
    /// Vùng VRAM chứa expert chép trước và dung lượng của nó.
    area: u64,
    area_len: usize,
    /// Expert nạp thẳng vào ô cache (`direct`).
    direct: direct::Direct,
    /// Expert của lô gần nhất: thẻ → (địa chỉ trong vùng, số byte, lệnh chép chứa nó).
    staged: HashMap<u64, (u64, usize, usize)>,
    /// Event của từng lệnh trong lô, dùng lại giữa các lô.
    marks: Vec<usize>,
    progress: Shared,
}

pub(crate) trait PrefetchOps {
    /// Tạo luồng phụ cùng stream và event của nó ở lần dùng đầu.
    fn ensure_prefetcher(&mut self) -> Result<(), GpuError>;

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
    fn ensure_prefetcher(&mut self) -> Result<(), GpuError> {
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
                .map_err(|err| {
                    GpuError::msg(llmk_env::text!(
                        "tạo luồng chép trước: {err}",
                        "creating prefetch thread: {err}"
                    ))
                })?;
            self.prefetcher = Some(Prefetcher {
                jobs: Some(tx),
                done,
                thread: Some(thread),
                stream,
                finish,
                retire,
                busy: 0,
                area: 0,
                area_len: 0,
                direct: direct::Direct::default(),
                staged: HashMap::new(),
                marks: Vec::new(),
                progress,
            });
        }
        Ok(())
    }

    fn prefetch_kick(&mut self, srcs: &[(u64, &[u8])]) -> Result<usize, GpuError> {
        if srcs.is_empty() {
            return Ok(0);
        }
        self.bind()?;
        self.ensure_copy_stream()?;
        self.prewarm_settle()?;
        self.prefetch_join()?;
        self.ensure_prefetcher()?;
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
        let pieces: Vec<Piece> = srcs
            .iter()
            .zip(&offsets)
            .map(|(&(_, src), &off)| self.piece(area + off as u64, src))
            .collect();
        let (mut jobs, job_of) = merge(&pieces, MERGE_BYTES);
        let marks = &self.prefetcher.as_ref().expect("vừa tạo").marks;
        for (job, &mark) in jobs.iter_mut().zip(marks) {
            job.mark = mark;
        }
        let p = self.prefetcher.as_mut().expect("vừa tạo");
        // Luồng phụ đang rảnh (đã join ở trên), nên đặt lại tiến độ trước khi giao lô là an toàn.
        publish(&p.progress, |q| {
            q.queued = 0;
            q.failed = false;
        });
        let sent = p.jobs.as_ref().is_some_and(|tx| tx.send(jobs).is_ok());
        if !sent {
            return Err(GpuError::msg(llmk_env::tr!(
                "luồng chép trước đã dừng",
                "prefetch thread has stopped"
            )));
        }
        p.busy += 1;
        for ((&(tag, src), &off), &k) in srcs.iter().zip(&offsets).zip(&job_of) {
            p.staged.insert(tag, (area + off as u64, src.len(), k));
        }
        Ok(srcs.len())
    }

    fn prefetch_join(&mut self) -> Result<(), GpuError> {
        let Some(p) = self.prefetcher.as_mut() else {
            return Ok(());
        };
        let mut failed = None;
        for _ in 0..std::mem::take(&mut p.busy) {
            match p.done.recv() {
                Ok(Ok(())) => {}
                Ok(Err(code)) => {
                    failed = Some(GpuError::cuda(
                        code,
                        llmk_env::text!(
                            "chép trước expert lỗi {code}",
                            "expert prefetch failed with error {code}"
                        ),
                    ));
                }
                Err(_) => {
                    failed = Some(GpuError::msg(llmk_env::tr!(
                        "luồng chép trước dừng",
                        "prefetch thread stopped"
                    )))
                }
            }
        }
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
            return Err(GpuError::msg(llmk_env::tr!(
                "chép trước dừng giữa lô",
                "prefetch stopped mid-batch"
            )));
        }
        self.bind()?;
        self.prewarm_settle()?;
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
            for &mark in p.marks.iter().chain(p.direct.events()) {
                (self.api.event_destroy)(mark as *mut c_void);
            }
        }
    }
}

#[cfg(test)]
mod tests;
