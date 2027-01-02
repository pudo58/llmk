//! Decode một token không đợi host giữa các lớp (`LLMK_GPU_FLOW`).
//!
//! Đường thường đợi card ở từng lớp để host tính cổng DeltaNet, gain HC và tra expert. Ở đây mọi
//! phép đó nằm trên compute stream; K/V mới và kết quả router chép vào buffer ghim, host chỉ đọc
//! sau lần đợi cuối token. Cùng kernel, cùng thứ tự nên trùng bit với đường thường.

use std::ffi::c_void;

use super::ops::*;
use super::{Cell, DevMat, Device, GpuError};
use llmk_consts::decoder::gpu::drv::flow::ROUTE_ROW;
use llmk_consts::decoder::gpu::kernel::K_FLOW_GATE;

/// Vùng của token đang chạy liền.
#[derive(Default)]
pub(crate) struct Flow {
    /// Buffer ghim: `[hàng router của mọi lớp | K, V, khoá indexer mới của từng lớp attention]`.
    host: usize,
    cap: usize,
    used: usize,
    /// `(slot KV, offset byte trong host, số giá trị, giá trị là FP16)`.
    kv: Vec<(usize, usize, usize, bool)>,
    /// Bảng hàng router trên card.
    pub(super) rows: u64,
    layers: usize,
    /// Hàng nhận kết quả router của lần `moe_gpu` kế; 0 là đường thường.
    route: Cell<u64>,
    /// `flow_delta` đã tính gain cho combine kế.
    gain: bool,
    /// Ô f32 bằng 1 trên card: gain của HC một luồng, vì inject luôn bằng 0.
    one: u64,
}

/// Trọng số và trạng thái một lớp DeltaNet, tất cả trên card.
pub(crate) struct FlowDelta {
    pub qkv: DevMat,
    pub beta: DevMat,
    pub proj: DevMat,
    pub x: u64,
    pub hist: u64,
    pub conv: u64,
    pub state: u64,
    pub norm: u64,
    pub dt: u64,
    pub a: u64,
    pub channels: usize,
    pub k: usize,
    pub n_qk: usize,
    pub n_v: usize,
    pub d: usize,
    pub eps: f32,
}

/// Kết quả đọc cuối token: 25 từ router mỗi lớp, và `(slot, K | V | khoá indexer)`.
pub(crate) type FlowOut = (Vec<[u32; 25]>, Vec<(usize, Vec<f32>)>);

/// Lệnh của token chạy liền trên compute stream.
pub(crate) trait FlowOps {
    /// Đầu token: đủ chỗ cho `layers` hàng router và `kv_bytes` byte K/V mới.
    fn flow_open(&mut self, layers: usize, kv_bytes: usize) -> Result<(), GpuError>;

    /// `out = [g (nv) | beta (nv)]` từ `[ba, dt, a]`, và gain HC của `inject` gần nhất.
    fn flow_gate(&self, gates: [u64; 4], n_v: usize, gain: u64) -> Result<(), GpuError>;

    /// DeltaNet một token kèm gain cho `flow_combine` kế. Trả con trỏ đầu ra.
    fn flow_delta(&mut self, l: &FlowDelta) -> Result<u64, GpuError>;

    /// Như `hc_combine(src, ..)` nhưng gain tính trên card.
    fn flow_combine(&mut self, src: u64, extra: u64, hidden: usize) -> Result<(), GpuError>;

    /// Kết quả router của lần `moe_gpu` kế vào hàng `layer`; `None` trả về đường thường.
    fn flow_route(&self, layer: Option<usize>) -> Result<(), GpuError>;

    /// Hàng router đang đặt, 0 khi đi đường thường.
    fn flow_row(&self) -> u64;

    /// Lớp có hàng router `row`.
    fn flow_index(&self, row: u64) -> Option<usize>;

    /// Giao ngay các lệnh đã xếp cho card. Trên WDDM driver gom lệnh, có thể giữ tới lần đợi kế.
    /// Khi băng ghi đang chạy thì để băng giao cả đoạn.
    fn submit(&self) -> Result<(), GpuError>;

    /// `submit` cả khi băng ghi đang chạy.
    fn stream_kick(&self) -> Result<(), GpuError>;

    /// Chỗ ghim cho `floats` giá trị K/V mới của `slot`; `half`: chúng về dạng FP16.
    fn flow_kv(&mut self, slot: usize, floats: usize, half: bool) -> Result<usize, GpuError>;

    /// Xếp lệnh đọc bảng router. Gọi trước lần đợi cuối token.
    /// Giao băng ghi và đẩy hàng đợi của driver xuống card, không đợi.
    fn flow_push(&self) -> Result<(), GpuError>;

    fn flow_close(&mut self) -> Result<(), GpuError>;

    /// Lấy kết quả. Chỉ gọi khi stream đã đợi xong sau `flow_close`.
    fn flow_take(&mut self) -> FlowOut;

    /// Buffer gain và vector của combine, ít nhất `need` byte.
    fn comb_reserve(&mut self, need: usize) -> Result<(), GpuError>;

    /// Ô f32 bằng 1 mà `flow_combine` dùng làm gain của HC một luồng; 0 khi chưa mở.
    fn flow_one(&self) -> u64;

    fn flow_release(&mut self);
}

impl FlowOps for Device {
    fn flow_open(&mut self, layers: usize, kv_bytes: usize) -> Result<(), GpuError> {
        self.flow.route.set(0);
        self.flow.gain = false;
        self.relay_close();
        self.flow.kv.clear();
        let rows = layers * ROUTE_ROW * 4;
        let need = rows + kv_bytes;
        if need > self.flow.cap || layers > self.flow.layers {
            self.bind()?;
            // Token trước dừng vì lỗi có thể còn DMA vào buffer cũ.
            self.stream_sync()?;
            self.flow_release();
            self.flow.rows = self.alloc(rows)?;
            self.flow.one = self.alloc(16)?;
            self.htod_bytes(self.flow.one, &1f32.to_le_bytes())?;
            self.flow.layers = layers;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; need > 0.
            self.check(unsafe { (self.api.host_alloc)(&mut ptr, need) })?;
            self.flow.host = ptr as usize;
            self.flow.cap = need;
        }
        self.flow.used = self.flow.layers * ROUTE_ROW * 4;
        Ok(())
    }

    fn flow_gate(
        &self,
        [mut ba, mut dt, mut a, mut out]: [u64; 4],
        n_v: usize,
        mut gain: u64,
    ) -> Result<(), GpuError> {
        let hc = self.hc_shape.2;
        let mut inject = self.hc_inject();
        let mut pnv = n_v as u32;
        let mut phc = hc as u32;
        let threads = n_v + hc;
        if inject == 0 || hc == 0 || gain == 0 || threads > 1024 {
            return Err(GpuError::msg(llmk_env::tr!(
                "cổng trên card lệch kích thước",
                "on-card gate size mismatch"
            )));
        }
        let mut args = args![ba, dt, a, out, inject, gain, pnv, phc];
        let block = threads.next_multiple_of(32) as u32;
        self.enqueue(self.kernels[K_FLOW_GATE], 1, block, &mut args)
    }

    fn flow_delta(&mut self, l: &FlowDelta) -> Result<u64, GpuError> {
        let (n_v, n_qk, d) = (l.n_v, l.n_qk, l.d);
        let hidden = self.hc_shape.3;
        if d != 128
            || l.k == 0
            || [l.x, l.hist, l.conv, l.state, l.norm, l.dt, l.a].contains(&0)
            || l.qkv.rows < l.channels
            || l.qkv.rows < (n_qk + n_v) * 2 * d
            || l.beta.rows != 2 * n_v
            || l.proj.cols != n_v * d
            || l.proj.rows != hidden
            || l.qkv.cols != l.beta.cols
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "DeltaNet chạy liền lệch kích thước",
                "chained DeltaNet size mismatch"
            )));
        }
        self.bind()?;
        let y_need = l.qkv.rows.max(l.proj.rows) * 4;
        let x_need = l.proj.cols * 4;
        let gate_need = l.beta.rows * 8;
        // `cuMemFree` không hứa đợi kernel đã xếp: buffer phải lớn thêm thì đợi card trước.
        if y_need > self.y_cap || x_need > self.x_cap || gate_need > self.scratch_cap {
            self.stream_sync()?;
        }
        self.grow_y(y_need)?;
        self.grow_x(x_need)?;
        self.grow_scratch(gate_need)?;
        self.comb_reserve((self.hc_shape.2.next_multiple_of(4) + hidden) * 4)?;
        let (ba, y, o) = (self.scratch, self.y, self.x);
        let g = ba + (l.beta.rows * 4) as u64;
        self.launch_kind(l.beta, l.x, ba)?;
        self.flow_gate([ba, l.dt, l.a, g], n_v, self.comb)?;
        self.flow.gain = true;
        self.launch_kind(l.qkv, l.x, y)?;
        if (l.channels, l.k, n_qk) == (8192, 4, 16) {
            self.delta_fused(y, l.hist, l.conv, l.eps)?;
        } else {
            self.launch_dwconv(y, l.hist, l.conv, y, l.channels, l.k)?;
            self.launch_silu(y, l.channels)?;
            self.launch_l2(y, n_qk * 2, l.eps)?;
        }
        let at = |heads: usize| y + (heads * d * 4) as u64;
        self.gdn_prepared(
            l.state,
            at(0),
            at(n_qk),
            at(n_qk * 2),
            at(n_qk * 2 + n_v),
            g,
            g + (n_v * 4) as u64,
            l.norm,
            n_qk,
            n_v,
            d,
            l.eps,
            o,
        )?;
        self.launch_kind(l.proj, o, y)?;
        Ok(y)
    }

    fn flow_combine(&mut self, src: u64, extra: u64, hidden: usize) -> Result<(), GpuError> {
        let (_, _, hc, width) = self.hc_shape;
        let total = hc * hidden;
        if src == 0 || hc == 0 || width != hidden || total * 4 > self.res_cap {
            return Err(GpuError::msg(llmk_env::tr!(
                "combine chạy liền lệch kích thước",
                "chained combine size mismatch"
            )));
        }
        self.bind()?;
        self.comb_reserve((hc.next_multiple_of(4) + hidden) * 4)?;
        let plain = self.hc_shape.1 == 0 && self.hcb_zero != 0 && self.hcb_zero == self.hcb;
        let gain = match std::mem::take(&mut self.flow.gain) {
            true => self.comb,
            false if plain && hc == 1 && self.flow.one != 0 => self.flow.one,
            false => {
                self.flow_gate([0; 4], 0, self.comb)?;
                self.comb
            }
        };
        self.comb_pending
            .set(Some((src, extra, gain, hidden as u32, total as u32)));
        Ok(())
    }

    fn flow_route(&self, layer: Option<usize>) -> Result<(), GpuError> {
        let row = match layer {
            Some(layer) if layer < self.flow.layers && self.flow.rows != 0 => {
                self.flow.rows + (layer * ROUTE_ROW * 4) as u64
            }
            Some(_) => {
                return Err(GpuError::msg(llmk_env::tr!(
                    "hàng router ngoài bảng",
                    "router row outside the table"
                )));
            }
            None => 0,
        };
        self.flow.route.set(row);
        Ok(())
    }

    fn flow_row(&self) -> u64 {
        self.flow.route.get()
    }

    fn flow_index(&self, row: u64) -> Option<usize> {
        let off = row
            .checked_sub(self.flow.rows)
            .filter(|_| self.flow.rows != 0)?;
        let layer = usize::try_from(off).ok()? / (ROUTE_ROW * 4);
        (layer < self.flow.layers).then_some(layer)
    }

    fn submit(&self) -> Result<(), GpuError> {
        if self.tape_on() {
            return Ok(());
        }
        self.stream_kick()
    }

    fn stream_kick(&self) -> Result<(), GpuError> {
        /// `CUDA_ERROR_NOT_READY`: stream còn lệnh, không phải lỗi.
        const NOT_READY: i32 = 600;
        let Some(query) = self.api.stream_query else {
            return Ok(());
        };
        // SAFETY: stream do context này tạo.
        match unsafe { query(self.stream as *mut c_void) } {
            NOT_READY => Ok(()),
            code => self.check(code),
        }
    }

    fn flow_kv(&mut self, slot: usize, floats: usize, half: bool) -> Result<usize, GpuError> {
        let at = self.flow.used;
        let end = at + floats * 4;
        if self.flow.host == 0 || end > self.flow.cap {
            return Err(GpuError::msg(llmk_env::tr!(
                "K/V chạy liền vượt buffer ghim",
                "chained K/V exceeds the pinned buffer"
            )));
        }
        self.flow.used = end;
        self.flow.kv.push((slot, at, floats, half));
        Ok(self.flow.host + at)
    }

    fn flow_push(&self) -> Result<(), GpuError> {
        self.bind()?;
        self.tape_flush()?;
        self.stream_kick()
    }

    fn flow_close(&mut self) -> Result<(), GpuError> {
        self.bind()?;
        self.tape_flush()?;
        // SAFETY: đầu buffer ghim đủ `layers` hàng; nguồn là bảng cùng cỡ của context này. Buffer
        // chỉ đổi trong `flow_open` sau khi đợi stream.
        self.check(unsafe {
            (self.api.dtoh_async)(
                self.flow.host as *mut c_void,
                self.flow.rows,
                self.flow.layers * ROUTE_ROW * 4,
                self.stream as *mut c_void,
            )
        })
    }

    fn flow_take(&mut self) -> FlowOut {
        let read = |at: usize, words: usize| {
            // SAFETY: `at + words * 4 <= cap`; caller đã đợi stream nên không còn DMA ghi vùng này.
            unsafe { std::slice::from_raw_parts((self.flow.host + at) as *const u32, words) }
        };
        let routes = (0..self.flow.layers)
            .map(|l| std::array::from_fn(|i| read(l * ROUTE_ROW * 4, ROUTE_ROW)[i]))
            .collect();
        let kv = std::mem::take(&mut self.flow.kv)
            .into_iter()
            .map(|(slot, at, n, half)| {
                if half {
                    // SAFETY: DMA đã ghi đúng `n` giá trị u16, phần đệm chưa ghi.
                    let rows = unsafe {
                        std::slice::from_raw_parts((self.flow.host + at) as *const u16, n)
                    };
                    let mut row = Vec::with_capacity(n);
                    llmk_cpu::widen_half(rows, &mut row);
                    return (slot, row);
                }
                (
                    slot,
                    read(at, n).iter().map(|&w| f32::from_bits(w)).collect(),
                )
            })
            .collect();
        (routes, kv)
    }

    fn comb_reserve(&mut self, need: usize) -> Result<(), GpuError> {
        if need <= self.comb_cap {
            return Ok(());
        }
        let old = self.comb;
        self.comb = 0;
        self.comb_cap = 0;
        self.free_ptr(old);
        self.comb = self.alloc(need)?;
        self.comb_cap = need;
        Ok(())
    }

    fn flow_one(&self) -> u64 {
        self.flow.one
    }

    fn flow_release(&mut self) {
        let old = std::mem::take(&mut self.flow);
        self.free_ptr(old.rows);
        self.free_ptr(old.one);
        if old.host != 0 {
            // SAFETY: buffer do `flow_open` cấp; caller đã đợi stream.
            unsafe { (self.api.host_free)(old.host as *mut c_void) };
        }
    }
}
