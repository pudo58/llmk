//! K/V mới của một lớp attention đọc về host: hai buffer ghim luân phiên, để card làm lớp kế trong lúc
//! host nối K/V của lớp trước.

use super::*;

/// Một buffer ghim. `bytes` khác 0: đang có lần đọc chưa ai lấy.
#[derive(Clone, Copy, Default)]
struct KvBuf {
    host: usize,
    cap: usize,
    event: usize,
    bytes: usize,
    /// Lần đọc đang treo mang giá trị FP16.
    half: bool,
}

/// Giá trị của lần đọc và stream chép nó.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvForm {
    /// f32, trên stream tính.
    Full,
    /// FP16, trên stream tính. Model MoE dùng cách này: stream thứ hai giành bus với việc nạp expert, đọc
    /// prompt chậm đi một phần tư.
    Half,
    /// FP16, trên stream riêng: kernel xếp sau không phải đợi. Cho model nằm trọn trên card.
    Side,
}

/// Hai buffer; `last` là buffer của lần `kv_back_start` gần nhất.
#[derive(Default)]
pub(crate) struct KvBack {
    bufs: [KvBuf; 2],
    last: usize,
    /// Stream của `KvForm::Side`, và event nó đợi ở stream tính.
    stream: usize,
    mark: usize,
}

pub(crate) trait KvBackOps {
    /// Xếp lệnh đọc K và V mới (`bytes` byte mỗi bảng) về buffer ghim, không đợi card. Vùng
    /// nguồn không được ghi lại trước khi lấy.
    fn kv_back_start(&mut self, src: [u64; 2], bytes: usize, form: KvForm) -> Result<(), GpuError>;

    /// Đợi rồi nối K, V vào cuối hai vector. `later`: số lần `kv_back_start` sau lần cần lấy (0 hoặc 1).
    /// Mỗi lần đọc chỉ lấy được một lần.
    fn kv_back_take(&mut self, rows: [&mut Vec<f32>; 2], later: usize) -> Result<(), GpuError>;

    /// Trả mọi thứ khi huỷ `Device`.
    fn kv_back_free(&mut self);
}

impl KvBackOps for Device {
    fn kv_back_start(&mut self, src: [u64; 2], bytes: usize, form: KvForm) -> Result<(), GpuError> {
        self.bind()?;
        let turn = 1 - self.kv_back.last;
        let mut buf = self.kv_back.bufs[turn];
        if buf.event == 0 {
            buf.event = new_event(self)?;
            self.kv_back.bufs[turn] = buf;
        }
        if buf.cap < 2 * bytes {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; bytes > 0.
            self.check(unsafe { (self.api.host_alloc)(&mut ptr, 2 * bytes) })?;
            let old = std::mem::replace(&mut buf.host, ptr as usize);
            buf.cap = 2 * bytes;
            self.kv_back.bufs[turn] = buf;
            if old != 0 {
                // Lần đọc trước có thể còn treo khi caller bỏ kết quả của nó.
                self.stream_sync()?;
                // SAFETY: event và buffer cũ do lần gọi trước tạo; đợi xong thì không DMA nào còn ghi.
                unsafe {
                    (self.api.event_sync)(buf.event as *mut c_void);
                    (self.api.host_free)(old as *mut c_void);
                }
            }
        }
        let side = form == KvForm::Side;
        let stream = if side {
            side_stream(self)?
        } else {
            self.stream as *mut c_void
        };
        for (i, src) in src.into_iter().enumerate() {
            // Buffer ghim đủ `2 * bytes`; nguồn là hàng KV của lô trong vùng của slot.
            let host = buf.host + i * bytes;
            if side {
                // SAFETY: như trên; stream đã đợi mọi kernel ghi nguồn.
                self.check(unsafe {
                    (self.api.dtoh_async)(host as *mut c_void, src, bytes, stream)
                })?;
            } else {
                self.read_back(host, src, bytes)?;
            }
        }
        // SAFETY: event và stream do context này tạo.
        self.check(unsafe { (self.api.event_record)(buf.event as *mut c_void, stream) })?;
        buf.bytes = bytes;
        buf.half = form != KvForm::Full;
        self.kv_back.bufs[turn] = buf;
        self.kv_back.last = turn;
        Ok(())
    }

    fn kv_back_take(&mut self, rows: [&mut Vec<f32>; 2], later: usize) -> Result<(), GpuError> {
        let slot = &mut self.kv_back.bufs[(self.kv_back.last + later) % 2];
        let buf = *slot;
        slot.bytes = 0;
        if buf.bytes == 0 || later > 1 {
            return Err(GpuError::msg(llmk_env::tr!(
                "chưa có K/V nào đang đọc về",
                "no K/V is being read back"
            )));
        }
        self.bind()?;
        // SAFETY: event do `kv_back_start` tạo và đã ghi sau hai lệnh chép.
        self.check(unsafe { (self.api.event_sync)(buf.event as *mut c_void) })?;
        for (i, dst) in rows.into_iter().enumerate() {
            let src = (buf.host + i * buf.bytes) as *const f32;
            if buf.half {
                // SAFETY: như dưới, `bytes / 2` giá trị u16.
                let rows = unsafe { std::slice::from_raw_parts(src.cast(), buf.bytes / 2) };
                llmk_cpu::widen_half(rows, dst);
                continue;
            }
            // SAFETY: DMA đã xong; buffer ghim căn trang, đủ `2 * bytes` byte f32.
            dst.extend_from_slice(unsafe { std::slice::from_raw_parts(src, buf.bytes / 4) });
        }
        Ok(())
    }

    fn kv_back_free(&mut self) {
        let KvBack {
            bufs, stream, mark, ..
        } = std::mem::take(&mut self.kv_back);
        // SAFETY: mọi handle do `kv_back_start` tạo; đợi stream riêng xong rồi mới huỷ.
        unsafe {
            if stream != 0 {
                (self.api.stream_sync)(stream as *mut c_void);
                (self.api.stream_destroy)(stream as *mut c_void);
            }
            for host in bufs.map(|buf| buf.host).into_iter().filter(|h| *h != 0) {
                (self.api.host_free)(host as *mut c_void);
            }
            for event in [mark, bufs[0].event, bufs[1].event] {
                if event != 0 {
                    (self.api.event_destroy)(event as *mut c_void);
                }
            }
        }
    }
}

fn new_event(dev: &Device) -> Result<usize, GpuError> {
    let mut event: *mut c_void = std::ptr::null_mut();
    // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
    dev.check(unsafe { (dev.api.event_create)(&mut event, 2) })?;
    Ok(event as usize)
}

/// Stream riêng, đã đợi mọi lệnh xếp tới lúc này ở stream tính.
fn side_stream(dev: &mut Device) -> Result<*mut c_void, GpuError> {
    if dev.kv_back.mark == 0 {
        dev.kv_back.mark = new_event(dev)?;
    }
    if dev.kv_back.stream == 0 {
        let mut stream: *mut c_void = std::ptr::null_mut();
        // SAFETY: context current; 1 = CU_STREAM_NON_BLOCKING.
        dev.check(unsafe { (dev.api.stream_create)(&mut stream, 1) })?;
        dev.kv_back.stream = stream as usize;
    }
    dev.tape_flush()?;
    let [side, mark] = [dev.kv_back.stream, dev.kv_back.mark].map(|p| p as *mut c_void);
    // SAFETY: event và hai stream do context này tạo.
    dev.check(unsafe { (dev.api.event_record)(mark, dev.stream as *mut c_void) })?;
    // SAFETY: như trên.
    dev.check(unsafe { (dev.api.stream_wait_event)(side, mark, 0) })?;
    Ok(side)
}
