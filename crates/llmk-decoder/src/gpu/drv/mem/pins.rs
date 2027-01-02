//! RAM chứa expert đã ghim với CUDA: DMA đọc thẳng, không qua buffer ghim trung gian.

use super::*;
use std::collections::BTreeMap;

/// Các vùng RAM đã đăng ký. Một vùng gồm nhiều expert liền nhau.
#[derive(Default)]
pub(crate) struct HostPins {
    /// Địa chỉ đầu -> số byte.
    at: BTreeMap<usize, usize>,
    /// (địa chỉ đầu, số byte, số expert) theo thứ tự đăng ký.
    order: Vec<(usize, usize, usize)>,
    /// Đã chạm hạn mức hoặc bị driver từ chối, và đã chừa `PIN_HEADROOM`: không ghim thêm.
    closed: bool,
}

impl HostPins {
    /// Chỉ bỏ vùng cuối khỏi cả hai sổ khi driver đã huỷ ghim.
    fn release_last(
        &mut self,
        unregister: impl FnOnce(usize) -> i32,
    ) -> Result<Option<usize>, GpuError> {
        let Some(&(at, len, _)) = self.order.last() else {
            return Ok(None);
        };
        let code = unregister(at);
        if code != 0 {
            return Err(GpuError::cuda(code, format!("cuMemHostUnregister {code}")));
        }
        self.order.pop();
        self.at.remove(&at);
        Ok(Some(len))
    }

    /// Địa chỉ đầu của vùng chứa trọn `src`. Một lệnh chép không được vắt qua hai vùng.
    pub(super) fn region(&self, src: &[u8]) -> Option<usize> {
        let at = src.as_ptr() as usize;
        let (&start, &len) = self.at.range(..=at).next_back()?;
        (at + src.len() <= start + len).then_some(start)
    }

    /// (số expert, số byte) đang ghim.
    fn total(&self) -> (usize, usize) {
        self.order
            .iter()
            .fold((0, 0), |(n, bytes), pin| (n + pin.2, bytes + pin.1))
    }
}

/// Gom các vùng liền nhau trong `blobs` (bỏ vùng rỗng) thành đoạn: (chỉ số đầu, số vùng).
fn runs(blobs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, &(at, len)) in blobs.iter().enumerate() {
        if len == 0 {
            continue;
        }
        match out.last_mut() {
            Some((first, n)) if *first + *n == i && blobs[i - 1].0 + blobs[i - 1].1 == at => {
                *n += 1;
            }
            _ => out.push((i, 1)),
        }
    }
    out
}

/// Số vùng đầu của `run` có tổng byte không vượt `room`.
fn fit(run: &[(usize, usize)], room: usize) -> usize {
    let mut used = 0usize;
    run.iter()
        .take_while(|(_, len)| {
            used = used.saturating_add(*len);
            used <= room
        })
        .count()
}

/// Ghim RAM chứa expert và chép thẳng từ đó.
pub(crate) trait PinOps {
    /// `src` nằm trong vùng đã ghim bằng `pin_hosts`: DMA đọc thẳng, không memcpy. Cùng phụ
    /// thuộc stream và event `copy_done` như đường qua buffer ghim; không dùng slot trung gian.
    fn upload_pinned(&self, dst: u64, src: &[u8]) -> Result<(), GpuError>;

    /// Đăng ký thêm các vùng RAM `blobs` với CUDA (`cuMemHostRegister`) theo thứ tự, bỏ qua vùng đã
    /// ghim, tới khi tổng chạm `limit` byte. Gọi được nhiều lần khi expert vào RAM dần. Vùng đầu
    /// tiên bị từ chối thì thôi hẳn, phần còn lại đi đường buffer ghim trung gian như cũ. `last`:
    /// không còn lần gọi nào nữa.
    ///
    /// Driver giới hạn tổng bộ nhớ ghim của tiến trình (trên máy 32 GB đo được khoảng 15 GiB),
    /// và các buffer ghim cấp sau này (slot chép, readback) dùng chung giới hạn đó. Vì vậy khi
    /// thôi ghim, hàm thử cấp `PIN_HEADROOM` byte ghim; không được thì huỷ bớt các vùng cuối cho
    /// tới khi được.
    ///
    /// # Safety
    /// Mỗi vùng phải giữ nguyên địa chỉ và nội dung, và còn sống, tới khi `unpin_hosts` chạy
    /// (muộn nhất là lúc `Device` bị huỷ).
    unsafe fn pin_hosts(
        &mut self,
        blobs: &[&[u8]],
        limit: usize,
        last: bool,
    ) -> Result<(), GpuError>;

    /// (số expert, số byte) đang ghim.
    fn pinned_hosts(&self) -> (usize, usize);

    /// Bước cuối của `pin_hosts`: chừa `PIN_HEADROOM` cho các buffer ghim cấp sau.
    fn pin_headroom(&mut self) -> Result<(), GpuError>;

    /// Các vùng đang ghim: (địa chỉ, số byte), địa chỉ tăng dần.
    fn host_spans(&self) -> Vec<(usize, usize)>;

    /// Huỷ vùng ghim sau cùng, sau khi stream chép đã xong. `false` khi không còn vùng nào. Sau đó `pin_hosts`
    /// ghim lại được.
    fn loosen_hosts(&mut self) -> Result<bool, GpuError>;

    /// Huỷ mọi đăng ký của `pin_hosts`, sau khi stream chép đã xong. Sau đó ghim lại từ đầu được.
    fn unpin_hosts(&mut self) -> Result<(), GpuError>;
}

impl PinOps for Device {
    fn upload_pinned(&self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        let cstream = self.cstream as *mut c_void;
        self.tape_flush()?;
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
        // SAFETY: `src` đã đăng ký với CUDA và, theo hợp đồng của `pin_hosts`, giữ nguyên địa
        // chỉ lẫn nội dung tới khi `unpin_hosts`; dst thuộc context hiện tại.
        self.check(unsafe { (self.api.htod_async)(dst, src.as_ptr().cast(), src.len(), cstream) })?;
        // SAFETY: event copy_done và cstream do ensure_copy_stream tạo.
        self.check(unsafe { (self.api.event_record)(self.copy_done as *mut c_void, cstream) })?;
        self.copies_pending.set(true);
        self.copy_inflight.set(self.copy_inflight.get() + 1);
        super::super::PIN_UP.fetch_add(1, Relaxed);
        Ok(())
    }

    unsafe fn pin_hosts(
        &mut self,
        blobs: &[&[u8]],
        limit: usize,
        last: bool,
    ) -> Result<(), GpuError> {
        // Bị từ chối thì chia đôi đoạn tới cỡ này rồi mới thôi.
        const PIN_MIN: usize = 64 << 20;
        if self.host_pins.closed {
            return Ok(());
        }
        self.bind()?;
        let at: Vec<(usize, usize)> = blobs
            .iter()
            .map(|b| (b.as_ptr() as usize, b.len()))
            .collect();
        let mut bytes = self.host_pins.total().1;
        let mut full = false;
        'all: for (first, n) in runs(&at) {
            let (mut i, end) = (first, first + n);
            if self.host_pins.region(blobs[first]).is_some() {
                continue;
            }
            let mut take = fit(&at[i..end], limit.saturating_sub(bytes));
            while i < end {
                let len: usize = at[i..i + take].iter().map(|b| b.1).sum();
                if take == 0 {
                    full = true;
                    break 'all;
                }
                // SAFETY: caller bảo đảm vùng nhớ sống và không đổi tới khi huỷ đăng ký; các
                // vùng của đoạn liền nhau.
                let code = unsafe { (self.api.host_register)(at[i].0 as *mut c_void, len, 0) };
                if code == 0 {
                    self.host_pins.at.insert(at[i].0, len);
                    self.host_pins.order.push((at[i].0, len, take));
                    bytes += len;
                    i += take;
                    take = take
                        .min(end - i)
                        .min(fit(&at[i..end], limit.saturating_sub(bytes)));
                } else if len > PIN_MIN && take > 1 {
                    take /= 2;
                } else {
                    llmk_env::say!(
                        "llmk: cuMemHostRegister từ chối ở {:.2} GiB (mã {code}), phần còn lại chép như cũ",
                        "llmk: cuMemHostRegister refused at {:.2} GiB (code {code}), the rest is copied as before",
                        bytes as f64 / (1u64 << 30) as f64
                    );
                    full = true;
                    break 'all;
                }
            }
        }
        if full || last {
            self.host_pins.closed = true;
            self.pin_headroom()?;
        }
        Ok(())
    }

    fn pinned_hosts(&self) -> (usize, usize) {
        self.host_pins.total()
    }

    fn pin_headroom(&mut self) -> Result<(), GpuError> {
        const PIN_HEADROOM: usize = 1 << 30;
        const PIN_BACKOFF: usize = 256 << 20;
        while !self.host_pins.order.is_empty() {
            let mut probe: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; chỉ thử cấp rồi trả ngay.
            if unsafe { (self.api.host_alloc)(&mut probe, PIN_HEADROOM) } == 0 {
                // SAFETY: probe vừa do host_alloc trả, chưa ai dùng.
                unsafe { (self.api.host_free)(probe) };
                break;
            }
            self.copy_sync()?;
            let mut back = 0usize;
            while back < PIN_BACKOFF {
                // SAFETY: đã đợi mọi lệnh chép từ vùng ghim này.
                let Some(len) = self
                    .host_pins
                    .release_last(|at| unsafe { (self.api.host_unregister)(at as *mut c_void) })?
                else {
                    break;
                };
                back += len;
            }
        }
        Ok(())
    }

    fn host_spans(&self) -> Vec<(usize, usize)> {
        self.host_pins.at.iter().map(|(&at, &n)| (at, n)).collect()
    }

    fn loosen_hosts(&mut self) -> Result<bool, GpuError> {
        if self.host_pins.order.is_empty() {
            return Ok(false);
        }
        self.bind()?;
        self.copy_sync()?;
        // SAFETY: đã đợi mọi lệnh chép từ vùng ghim này.
        let released = self
            .host_pins
            .release_last(|at| unsafe { (self.api.host_unregister)(at as *mut c_void) })?;
        self.host_pins.closed = false;
        Ok(released.is_some())
    }

    fn unpin_hosts(&mut self) -> Result<(), GpuError> {
        if self.host_pins.at.is_empty() {
            self.host_pins.closed = false;
            return Ok(());
        }
        self.bind()?;
        self.copy_sync()?;
        let mut failed = 0;
        self.host_pins.at.retain(|&at, _| {
            // SAFETY: địa chỉ do `pin_hosts` đăng ký; không lệnh chép nào còn đọc nó.
            let code = unsafe { (self.api.host_unregister)(at as *mut c_void) };
            if code != 0 {
                failed = code;
            }
            code != 0
        });
        self.host_pins
            .order
            .retain(|pin| self.host_pins.at.contains_key(&pin.0));
        self.check(failed)?;
        self.host_pins.closed = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_unregister_keeps_the_span_for_retry() {
        let mut pins = HostPins {
            at: BTreeMap::from([(100, 64)]),
            order: vec![(100, 64, 2)],
            closed: false,
        };
        assert!(pins.release_last(|_| 1).is_err());
        assert_eq!(pins.total(), (2, 64));
        assert_eq!(pins.at.get(&100), Some(&64));
        assert_eq!(pins.release_last(|_| 0).unwrap(), Some(64));
        assert!(pins.order.is_empty() && pins.at.is_empty());
    }

    #[test]
    fn runs_join_only_touching_blobs() {
        let at = [(100, 10), (110, 10), (130, 5), (0, 0), (135, 5), (140, 5)];
        assert_eq!(runs(&at), [(0, 2), (2, 1), (4, 2)]);
        assert!(runs(&[]).is_empty());
    }

    #[test]
    fn fit_stops_before_the_limit() {
        let run = [(0, 10), (10, 10), (20, 10)];
        assert_eq!(fit(&run, 25), 2);
        assert_eq!(fit(&run, 30), 3);
        assert_eq!(fit(&run, 9), 0);
    }

    #[test]
    fn region_needs_the_whole_blob_inside() {
        let ram = [0u8; 64];
        let at = ram.as_ptr() as usize;
        let pins = HostPins {
            at: BTreeMap::from([(at + 8, 16), (at + 24, 16)]),
            order: vec![(at + 8, 16, 1), (at + 24, 16, 2)],
            closed: false,
        };
        assert_eq!(pins.total(), (3, 32));
        assert_eq!(pins.region(&ram[8..24]), Some(at + 8));
        assert_eq!(pins.region(&ram[12..20]), Some(at + 8));
        assert_eq!(pins.region(&ram[24..40]), Some(at + 24));
        assert_eq!(pins.region(&ram[20..28]), None);
        assert_eq!(pins.region(&ram[0..8]), None);
        assert_eq!(pins.region(&ram[36..44]), None);
    }
}
