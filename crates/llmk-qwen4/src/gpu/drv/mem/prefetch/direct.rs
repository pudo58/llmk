//! Nạp sẵn: luồng phụ chép expert thẳng vào ô cache đã cấp, không qua vùng chép trước.
//!
//! Luồng chính chỉ ghi sổ cache, không phải đợi hàng lệnh của stream chép vơi theo tốc độ DMA.

use super::*;

pub(crate) trait PrewarmOps {
    /// Giao cho luồng phụ việc chép `jobs` (ô device, nguồn host) thẳng vào ô cache. Lô chép
    /// trước đang chạy được join trước; vùng chép trước và các expert đang nằm trong đó giữ
    /// nguyên. Trả `false` (không chép gì) khi chưa có luồng phụ.
    ///
    /// DMA chạy sau mọi lệnh đã xếp trên stream tính và stream chép. Caller giữ nguồn sống tới
    /// khi `prewarm_fence` rồi `copy_sync` xong.
    fn prewarm_kick(&mut self, jobs: &[(u64, &[u8])]) -> Result<bool, GpuError>;

    /// Đợi luồng phụ xếp xong lô nạp sẵn, rồi cho stream chép đợi DMA của lô: mọi lệnh chép và
    /// mọi kernel đợi `wait_copies` về sau chạy sau khi byte đã vào ô.
    fn prewarm_fence(&mut self) -> Result<(), GpuError>;
}

impl PrewarmOps for Device {
    fn prewarm_kick(&mut self, jobs: &[(u64, &[u8])]) -> Result<bool, GpuError> {
        if jobs.is_empty() {
            return Ok(true);
        }
        if self.prefetcher.is_none() {
            return Ok(false);
        }
        self.bind()?;
        self.ensure_copy_stream()?;
        self.prefetch_join()?;
        let p = self.prefetcher.as_ref().expect("đã kiểm");
        let (pstream, retire, finish) =
            (p.stream as *mut c_void, p.retire as *mut c_void, p.finish);
        let cstream = self.cstream as *mut c_void;
        // Ô có thể vừa được trả sau lệnh đọc của stream tính hoặc lệnh chép đã xếp.
        // SAFETY: event và stream do context này tạo.
        self.check(unsafe { (self.api.event_record)(retire, cstream) })?;
        // SAFETY: như trên.
        self.check(unsafe { (self.api.stream_wait_event)(pstream, retire, 0) })?;
        // SAFETY: như trên.
        self.check(unsafe {
            (self.api.event_record)(self.compute_done as *mut c_void, self.stream as *mut c_void)
        })?;
        // SAFETY: như trên.
        self.check(unsafe {
            (self.api.stream_wait_event)(pstream, self.compute_done as *mut c_void, 0)
        })?;
        let batch: Vec<Job> = jobs
            .iter()
            .map(|&(dst, src)| {
                let at = src.as_ptr() as usize;
                Job {
                    dst,
                    src: at,
                    len: src.len(),
                    pinned: self.host_pins.get(&at).is_some_and(|&len| len >= src.len()),
                    mark: finish,
                    track: false,
                }
            })
            .collect();
        let p = self.prefetcher.as_mut().expect("đã kiểm");
        let sent = p.jobs.as_ref().is_some_and(|tx| tx.send(batch).is_ok());
        if !sent {
            return Err(GpuError::msg("luồng chép trước đã dừng"));
        }
        p.busy = true;
        Ok(true)
    }

    fn prewarm_fence(&mut self) -> Result<(), GpuError> {
        self.prefetch_join()?;
        let Some(p) = self.prefetcher.as_ref() else {
            return Ok(());
        };
        let finish = p.finish as *mut c_void;
        self.bind()?;
        self.ensure_copy_stream()?;
        // SAFETY: event do context này tạo, luồng phụ đã ghi nó sau lệnh cuối của lô (đã join).
        self.check(unsafe {
            (self.api.stream_wait_event)(self.cstream as *mut c_void, finish, 0)
        })?;
        self.copies_pending.set(true);
        Ok(())
    }
}
