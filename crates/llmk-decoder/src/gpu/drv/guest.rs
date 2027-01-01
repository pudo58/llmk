//! Hai ô trọng số trên card cho các lớp không nằm sẵn ở đó: lúc đọc prompt, lớp này chạy trong một ô còn lớp
//! kế được chép vào ô kia trên stream riêng.
//!
//! Mỗi ô có hai event: `ready` ghi sau lệnh chép (stream tính đợi nó trước khi dùng ô), `mark` ghi sau kernel
//! cuối dùng ô (lệnh chép kế vào ô đợi nó).

use super::*;

#[derive(Clone, Copy, Default)]
struct GuestCell {
    dev: u64,
    /// Vùng ghim cùng cỡ mà CPU chép trọng số vào trước.
    host: usize,
    ready: usize,
    mark: usize,
}

#[derive(Default)]
pub(crate) struct GuestPort {
    cells: [GuestCell; 2],
    /// Byte một ô trên card, 0 khi chỗ đó đã trả.
    bytes: usize,
    /// Byte một vùng ghim. Vùng ghim, event và stream sống lâu hơn ô trên card: cấp lại mất vài trăm ms.
    staged: usize,
    stream: usize,
}

pub(crate) trait GuestOps {
    /// Cấp hai ô `bytes` byte nếu chưa có. Lỗi thì chưa giữ gì.
    fn guest_open(&mut self, bytes: usize) -> Result<(), GpuError>;

    /// Chép các mảnh `(trọng số, chỗ trong ô)` vào ô `cell`, không đợi card.
    fn guest_load(&mut self, cell: usize, parts: &[(&[u8], usize)]) -> Result<(), GpuError>;

    /// Địa chỉ ô trên card.
    fn guest_at(&self, cell: usize) -> u64;

    /// Kernel xếp sau lệnh này thấy nội dung vừa chép vào ô.
    fn guest_enter(&self, cell: usize) -> Result<(), GpuError>;

    /// Mọi kernel dùng ô đã xếp: lần chép kế vào ô chỉ chạy sau chúng.
    fn guest_leave(&self, cell: usize) -> Result<(), GpuError>;

    /// Byte VRAM hai ô đang giữ.
    fn guest_bytes(&self) -> usize;

    /// Trả mọi thứ, sau khi card đã xong.
    fn guest_free(&mut self);

    /// VRAM của các vùng chỉ lượt đọc prompt dùng: hai ô khách và vùng tạm của phép nhân.
    fn batch_bytes(&self) -> usize;

    /// Trả VRAM của các vùng đó, sau khi card đã xong. Lô đọc kế tự cấp lại.
    fn batch_free(&mut self) -> Result<(), GpuError>;
}

fn event(dev: &Device) -> Result<usize, GpuError> {
    let mut event: *mut c_void = std::ptr::null_mut();
    // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
    dev.check(unsafe { (dev.api.event_create)(&mut event, 2) })?;
    Ok(event as usize)
}

/// Chép song song các mảnh vào vùng ghim ở `host`.
fn stage(host: usize, parts: &[(&[u8], usize)]) {
    const PIECE: usize = 1 << 20;
    let pieces: Vec<(usize, usize, usize)> = parts
        .iter()
        .flat_map(|(src, at)| {
            let (src, at) = (*src, *at);
            (0..src.len()).step_by(PIECE).map(move |off| {
                let len = PIECE.min(src.len() - off);
                (src.as_ptr() as usize + off, host + at + off, len)
            })
        })
        .collect();
    llmk_cpu::parallel_for(pieces.len(), &|start, end| {
        for &(src, dst, len) in &pieces[start..end] {
            // SAFETY: mảnh nằm trong lát nguồn còn được mượn; các đích không chồng nhau và nằm trong ô.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
    });
}

impl GuestOps for Device {
    fn guest_open(&mut self, bytes: usize) -> Result<(), GpuError> {
        if self.guest.bytes >= bytes {
            return Ok(());
        }
        if self.guest.staged >= bytes {
            let bytes = self.guest.staged;
            for cell in 0..2 {
                self.guest.cells[cell].dev = match self.alloc(bytes) {
                    Ok(ptr) => ptr,
                    Err(err) => {
                        let first = std::mem::take(&mut self.guest.cells[0].dev);
                        self.free_ptr(first);
                        return Err(err);
                    }
                };
            }
            self.guest.bytes = bytes;
            return Ok(());
        }
        self.guest_free();
        self.bind()?;
        let open = |dev: &mut Self| -> Result<(), GpuError> {
            let mut stream: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; 1 = CU_STREAM_NON_BLOCKING.
            dev.check(unsafe { (dev.api.stream_create)(&mut stream, 1) })?;
            dev.guest.stream = stream as usize;
            for cell in 0..2 {
                dev.guest.cells[cell].dev = dev.alloc(bytes)?;
                let mut host: *mut c_void = std::ptr::null_mut();
                // SAFETY: context current; bytes > 0.
                dev.check(unsafe { (dev.api.host_alloc)(&mut host, bytes) })?;
                dev.guest.cells[cell].host = host as usize;
                dev.guest.cells[cell].ready = event(dev)?;
                dev.guest.cells[cell].mark = event(dev)?;
            }
            Ok(())
        };
        if let Err(err) = open(self) {
            self.guest_free();
            return Err(err);
        }
        self.guest.bytes = bytes;
        self.guest.staged = bytes;
        Ok(())
    }

    fn guest_load(&mut self, cell: usize, parts: &[(&[u8], usize)]) -> Result<(), GpuError> {
        let end = parts.iter().map(|(src, at)| at + src.len()).max();
        let len = end.unwrap_or(0);
        let GuestCell {
            dev,
            host,
            ready,
            mark,
        } = self.guest.cells[cell];
        if len == 0 || len > self.guest.bytes {
            return Err(GpuError::msg(llmk_env::tr!(
                "lớp khách lệch kích thước ô",
                "guest layer does not match the slot size"
            )));
        }
        self.bind()?;
        let stream = self.guest.stream as *mut c_void;
        // SAFETY: event do `guest_open` tạo. Lần chép trước từ vùng ghim này xong thì mới ghi đè.
        self.check(unsafe { (self.api.event_sync)(ready as *mut c_void) })?;
        stage(host, parts);
        // SAFETY: event và stream của context này; hai vùng dài `guest.bytes`.
        unsafe {
            self.check((self.api.stream_wait_event)(stream, mark as *mut c_void, 0))?;
            self.check((self.api.htod_async)(dev, host as *const _, len, stream))?;
            self.check((self.api.event_record)(ready as *mut c_void, stream))?;
        }
        Ok(())
    }

    fn guest_at(&self, cell: usize) -> u64 {
        self.guest.cells[cell].dev
    }

    fn guest_enter(&self, cell: usize) -> Result<(), GpuError> {
        self.bind()?;
        self.tape_flush()?;
        let ready = self.guest.cells[cell].ready as *mut c_void;
        // SAFETY: event và stream của context này.
        self.check(unsafe { (self.api.stream_wait_event)(self.stream as *mut c_void, ready, 0) })
    }

    fn guest_leave(&self, cell: usize) -> Result<(), GpuError> {
        self.bind()?;
        self.tape_flush()?;
        let mark = self.guest.cells[cell].mark as *mut c_void;
        // SAFETY: event và stream của context này.
        self.check(unsafe { (self.api.event_record)(mark, self.stream as *mut c_void) })
    }

    fn guest_bytes(&self) -> usize {
        self.guest
            .cells
            .iter()
            .map(|cell| self.mem.size_of(cell.dev))
            .sum()
    }

    fn batch_bytes(&self) -> usize {
        self.guest_bytes() + self.mem.size_of(self.mma)
    }

    fn batch_free(&mut self) -> Result<(), GpuError> {
        self.drain()?;
        if self.guest.stream != 0 {
            // SAFETY: stream của context này, do `guest_open` tạo.
            self.check(unsafe { (self.api.stream_sync)(self.guest.stream as *mut c_void) })?;
        }
        self.guest.bytes = 0;
        for cell in 0..2 {
            let dev = std::mem::take(&mut self.guest.cells[cell].dev);
            self.free_ptr(dev);
        }
        let mma = std::mem::take(&mut self.mma);
        self.mma_cap = 0;
        self.free_ptr(mma);
        Ok(())
    }

    fn guest_free(&mut self) {
        let old = std::mem::take(&mut self.guest);
        // SAFETY: mọi handle do `guest_open` tạo; đợi cả hai stream rồi mới huỷ.
        unsafe {
            if old.stream != 0 {
                (self.api.stream_sync)(self.stream as *mut c_void);
                (self.api.stream_sync)(old.stream as *mut c_void);
                (self.api.stream_destroy)(old.stream as *mut c_void);
            }
            for cell in old.cells {
                for event in [cell.ready, cell.mark].into_iter().filter(|e| *e != 0) {
                    (self.api.event_destroy)(event as *mut c_void);
                }
                if cell.host != 0 {
                    (self.api.host_free)(cell.host as *mut c_void);
                }
            }
        }
        for cell in old.cells {
            self.free_ptr(cell.dev);
        }
    }
}
