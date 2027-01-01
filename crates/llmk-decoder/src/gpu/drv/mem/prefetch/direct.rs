//! Nạp thẳng: luồng phụ chép expert của các lớp sắp chạy vào ô cache đã cấp, không qua vùng
//! chép trước.
//!
//! Luồng chính chỉ ghi sổ cache rồi giao từng lớp; nhiều lớp có thể xếp hàng cùng lúc. Mỗi lớp có
//! event riêng, nên MoE của lớp nào chỉ đợi byte của lớp đó và các lớp giao trước nó.

use super::*;

/// Event của một lớp: ghi sau lệnh chép cuối, và hai mốc của stream tính, stream chép lúc giao.
#[derive(Clone, Copy, Default)]
struct LayerEvents {
    done: usize,
    compute: usize,
    copy: usize,
}

/// Sổ các lớp đã giao cho luồng phụ. Số lệnh đếm dồn từ lúc tạo luồng, như `Progress::direct`.
#[derive(Default)]
pub(super) struct Direct {
    /// Lớp -> (số lệnh đã giao tới hết lớp, event sau lệnh đó).
    layers: HashMap<usize, (usize, usize)>,
    events: HashMap<usize, LayerEvents>,
    /// Lớp giao gần nhất, cùng dạng với `layers`.
    last: (usize, usize),
    /// Số lệnh mà stream chép đã đợi.
    waited: Cell<usize>,
}

impl Direct {
    pub(super) fn events(&self) -> impl Iterator<Item = &usize> {
        self.events
            .values()
            .flat_map(|e| [&e.done, &e.compute, &e.copy])
            .filter(|&&e| e != 0)
    }
}

pub(crate) trait PrewarmOps {
    /// Giao cho luồng phụ việc chép expert của `layer` (ô device, nguồn host) vào ô cache.
    ///
    /// DMA chạy sau mọi lệnh đã xếp trên stream tính và stream chép tới lúc này, nên ô vừa lấy của
    /// expert khác được ghi đè sau khi kernel đọc nó xong. Caller giữ nguồn sống tới khi
    /// `copy_sync` xong, và gọi `prewarm_layer` trước khi xếp kernel đọc expert của lớp.
    fn prewarm_kick(&mut self, layer: usize, jobs: &[(u64, &[u8])]) -> Result<(), GpuError>;

    /// Đợi luồng phụ xếp hết `layer`, rồi cho stream chép đợi DMA của lớp đó và các lớp giao
    /// trước: mọi lệnh chép và mọi kernel đợi `wait_copies` về sau chạy sau khi byte đã vào ô. Lớp
    /// chưa giao thì không làm gì.
    fn prewarm_layer(&self, layer: usize) -> Result<(), GpuError>;

    /// `prewarm_layer` cho mọi lớp đã giao. Mọi lệnh ghi vào ô cache và mọi lần đợi stream chép gọi
    /// hàm này trước, nên không lệnh nào của stream chép chạy trước DMA còn treo.
    fn prewarm_settle(&self) -> Result<(), GpuError>;
}

impl Device {
    pub(super) fn piece(&self, dst: u64, src: &[u8]) -> Piece {
        Piece {
            dst,
            src: src.as_ptr() as usize,
            len: src.len(),
            region: self.host_pins.region(src),
            first: self.mem.size_of(dst) != 0,
        }
    }
}

/// Stream chép đợi lệnh thứ `end` của luồng phụ (event `mark`), sau khi luồng phụ đã xếp nó.
fn wait_direct(dev: &Device, p: &Prefetcher, (end, mark): (usize, usize)) -> Result<(), GpuError> {
    if end <= p.direct.waited.get() {
        return Ok(());
    }
    let failed = {
        let (lock, cvar) = &*p.progress;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        while q.direct < end && !q.failed {
            q = cvar.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        q.direct < end
    };
    p.direct.waited.set(end);
    if failed {
        return Err(GpuError::msg(llmk_env::tr!(
            "nạp thẳng expert dừng giữa lô",
            "direct expert load stopped mid-batch"
        )));
    }
    let cstream = dev.cstream as *mut c_void;
    // SAFETY: ctx là primary context đã retain.
    dev.check(unsafe { (dev.api.set_current)(dev.ctx as *mut c_void) })?;
    // SAFETY: context này tạo event và stream; luồng phụ đã ghi event sau lệnh `end`.
    dev.check(unsafe { (dev.api.stream_wait_event)(cstream, mark as *mut c_void, 0) })?;
    // SAFETY: như trên. `wait_copies` đợi `copy_done`, nên ghi lại nó sau lệnh đợi.
    dev.check(unsafe { (dev.api.event_record)(dev.copy_done as *mut c_void, cstream) })?;
    dev.copies_pending.set(true);
    Ok(())
}

impl PrewarmOps for Device {
    fn prewarm_kick(&mut self, layer: usize, jobs: &[(u64, &[u8])]) -> Result<(), GpuError> {
        if jobs.is_empty() {
            return Ok(());
        }
        self.bind()?;
        self.ensure_copy_stream()?;
        self.ensure_prefetcher()?;
        let p = self.prefetcher.as_mut().expect("vừa tạo");
        // Event của lớp chỉ được ghi lại khi lần giao trước của nó đã có người đợi.
        let old = p.direct.layers.get(&layer).copied().unwrap_or_default();
        let mut events = p.direct.events.get(&layer).copied().unwrap_or_default();
        wait_direct(self, self.prefetcher.as_ref().expect("vừa tạo"), old)?;
        for slot in [&mut events.done, &mut events.compute, &mut events.copy] {
            if *slot == 0 {
                let mut e: *mut c_void = std::ptr::null_mut();
                // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
                let code = unsafe { (self.api.event_create)(&mut e, 2) };
                *slot = e as usize;
                self.check(code)?;
            }
        }
        let direct = &mut self.prefetcher.as_mut().expect("vừa tạo").direct;
        direct.events.insert(layer, events);
        for (event, stream) in [(events.compute, self.stream), (events.copy, self.cstream)] {
            // SAFETY: event và stream do context này tạo.
            self.check(unsafe {
                (self.api.event_record)(event as *mut c_void, stream as *mut c_void)
            })?;
        }
        let pieces: Vec<Piece> = jobs
            .iter()
            .map(|&(dst, src)| self.piece(dst, src))
            .collect();
        let (mut batch, _) = merge(&pieces, MERGE_BYTES);
        for job in &mut batch {
            job.track = false;
        }
        batch[0].before = [events.compute, events.copy];
        batch.last_mut().expect("có lệnh").mark = events.done;
        let count = batch.len();
        let p = self.prefetcher.as_mut().expect("vừa tạo");
        if !p.jobs.as_ref().is_some_and(|tx| tx.send(batch).is_ok()) {
            return Err(GpuError::msg(llmk_env::tr!(
                "luồng chép trước đã dừng",
                "prefetch thread has stopped"
            )));
        }
        p.busy += 1;
        p.direct.last = (p.direct.last.0 + count, events.done);
        p.direct.layers.insert(layer, p.direct.last);
        Ok(())
    }

    fn prewarm_layer(&self, layer: usize) -> Result<(), GpuError> {
        match &self.prefetcher {
            Some(p) => match p.direct.layers.get(&layer) {
                Some(&at) => wait_direct(self, p, at),
                None => Ok(()),
            },
            None => Ok(()),
        }
    }

    fn prewarm_settle(&self) -> Result<(), GpuError> {
        match &self.prefetcher {
            Some(p) => wait_direct(self, p, p.direct.last),
            None => Ok(()),
        }
    }
}
