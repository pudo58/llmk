//! MoE trên card: expert gộp, route trên GPU (L16/L17), SwiGLU và trộn expert.

use super::*;

mod batch;
mod fast;
mod fp4;
mod many;
mod plain;
pub(crate) use batch::*;
pub(crate) use fast::*;
pub(crate) use fp4::*;
pub(crate) use many::MoeManyOps;
pub(crate) use plain::MoePlainOps;

pub(super) use llmk_consts::decoder::gpu::drv::moe::COLD_CHUNK;
use llmk_consts::decoder::gpu::drv::moe::{FFN_TILE, ROUTE_BATCH_TILE};

pub(crate) struct MoeLaunch<'a> {
    pub gates: &'a [DevMat],
    pub ups: &'a [DevMat],
    pub downs: &'a [DevMat],
    pub weights: &'a [f32],
    /// `(gate, up, down)` của expert dùng chung, cộng thêm với `shared_gain`.
    pub shared: Option<(DevMat, DevMat, DevMat)>,
    pub shared_gain: f32,
    pub x: &'a [f32],
    /// `x` đã nằm trên card (căn 16 byte) thì khỏi chép lên; 0 là chép `x`.
    pub x_dev: u64,
    pub hidden: usize,
    pub intermediate: usize,
}

/// PREFILL_1000 mục 2: một cặp (token, expert nguội) của lô prefill.
#[derive(Clone, Copy)]
pub(crate) struct ColdPair {
    pub gate: DevMat,
    pub up: DevMat,
    pub down: DevMat,
    /// `mixed` của token, đã nằm trên card (căn 16 byte).
    pub x: u64,
    pub scale: f32,
}

/// Vị trí (tính theo f32) các vùng trong scratch của một lần xếp `moe_cold_chunk`.
struct ColdLayout {
    off_gate: usize,
    off_up: usize,
    off_h: usize,
    off_down: usize,
    off_a: usize,
    off_seg: usize,
    off_dst: usize,
    off_tab: usize,
    need: usize,
}

fn cold_layout(n: usize, t: usize, hidden: usize, inter: usize) -> ColdLayout {
    let off_gate = 0usize;
    let off_up = off_gate + n * inter;
    let off_h = off_up + n * inter;
    let off_down = off_h + n * inter;
    let off_a = off_down + n * hidden;
    // Sau hệ số expert: `t + 1` mốc đoạn (u32), rồi `t` con trỏ đích (u64, căn 8 byte).
    let off_seg = off_a + n;
    let off_dst = (off_seg + t + 1).next_multiple_of(2);
    let off_tab = off_dst + 2 * t;
    ColdLayout {
        off_gate,
        off_up,
        off_h,
        off_down,
        off_a,
        off_seg,
        off_dst,
        off_tab,
        need: off_tab + 2 * 3 * 3 * n,
    }
}

/// MoE decode: xếp expert trúng, router trên card.
pub(crate) trait MoeOps {
    /// Expert nguội của nhiều token. Token `s` có `segs[s].0` cặp liền nhau trong `pairs`;
    /// tổng có trọng số của chúng ghi vào `segs[s].1` (`hidden` f32 trên card). Cùng kernel
    /// GEMV, SwiGLU và cùng thứ tự cộng với `moe_enqueue` không shared, nên kết quả trùng từng
    /// bit với đường từng token. Không đợi.
    fn moe_cold(
        &mut self,
        pairs: &[ColdPair],
        segs: &[(usize, u64)],
        hidden: usize,
        inter: usize,
    ) -> Result<(), GpuError>;

    fn moe_cold_chunk(
        &mut self,
        pairs: &[ColdPair],
        segs: &[(usize, u64)],
        hidden: usize,
        inter: usize,
    ) -> Result<(), GpuError>;

    #[cfg(test)]
    fn moe(&mut self, job: &MoeLaunch<'_>, y: &mut [f32]) -> Result<(), GpuError>;

    /// Xếp MoE (expert routed trên card và shared) lên stream, không đợi.
    /// Trả con trỏ device của `y`; đọc bằng `finish_into` trước lần dùng scratch kế.
    fn moe_enqueue(&mut self, job: &MoeLaunch<'_>) -> Result<u64, GpuError>;

    /// L16: MoE chọn expert trên card. Router GEMV, `moe_route` (softmax, top-8, gain, tra bảng
    /// expert `tab_row`, dựng bảng con trỏ batched), rồi gate/up/swiglu/down/mix của expert
    /// trúng + shared xếp luôn, không đợi host. Host chỉ đợi event đọc sớm (ID, trọng số, cờ
    /// trúng, `inject`, `mixed`). `pending`: các ô bảng (địa chỉ, 4 u64) cần ghi trước, sau
    /// khi stream tính đợi copy expert. Trả con trỏ `y` (cộng của expert trúng + shared).
    #[allow(clippy::too_many_arguments)]
    fn moe_gpu(
        &mut self,
        router: DevMat,
        x_dev: u64,
        tab_row: u64,
        sgate: u64,
        kinds: [DevKind; 2],
        shared: (DevMat, DevMat, DevMat),
        inter: usize,
        pending: &[(u64, [u64; 4])],
        inject: &mut [f32],
        mixed: &mut [f32],
        rb: &mut [u32; 25],
    ) -> Result<u64, GpuError>;
}

impl MoeOps for Device {
    fn moe_cold(
        &mut self,
        pairs: &[ColdPair],
        segs: &[(usize, u64)],
        hidden: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        let total: usize = segs.iter().map(|seg| seg.0).sum();
        if total != pairs.len() || segs.iter().any(|seg| seg.0 == 0 || seg.0 > COLD_CHUNK) {
            return Err(GpuError::msg(llmk_env::tr!(
                "expert nguội lệch đoạn",
                "cold expert segment mismatch"
            )));
        }
        for pair in pairs {
            if pair.gate.rows != inter
                || pair.gate.cols != hidden
                || pair.up.rows != inter
                || pair.up.cols != hidden
                || pair.down.rows != hidden
                || pair.down.cols != inter
                || pair.x == 0
                || !pair.x.is_multiple_of(16)
            {
                return Err(GpuError::msg(llmk_env::tr!(
                    "expert nguội lệch kích thước",
                    "cold expert size mismatch"
                )));
            }
        }
        if pairs.is_empty() {
            return Ok(());
        }
        // (cặp đầu, số cặp, đoạn đầu, đoạn cuối) của từng lần xếp.
        let mut chunks = Vec::new();
        let (mut at, mut s0) = (0usize, 0usize);
        while s0 < segs.len() {
            let (mut s1, mut n) = (s0, 0usize);
            while s1 < segs.len() && n + segs[s1].0 <= COLD_CHUNK {
                n += segs[s1].0;
                s1 += 1;
            }
            chunks.push((at, n, s0, s1));
            at += n;
            s0 = s1;
        }
        let need = chunks
            .iter()
            .map(|&(_, n, s0, s1)| cold_layout(n, s1 - s0, hidden, inter).need)
            .max()
            .unwrap_or(0);
        self.bind().map_err(no_retry)?;
        // R8: cấp scratch đủ cho lần xếp lớn nhất trước mọi launch. OOM ở đây chưa ghi gì nên
        // caller được đẩy expert rồi thử lại; mọi lỗi sau đó không được thử lại.
        self.grow_scratch(need.saturating_mul(4))?;
        self.wait_copies().map_err(no_retry)?;
        for (at, n, s0, s1) in chunks {
            self.moe_cold_chunk(&pairs[at..at + n], &segs[s0..s1], hidden, inter)
                .map_err(no_retry)?;
        }
        Ok(())
    }

    fn moe_cold_chunk(
        &mut self,
        pairs: &[ColdPair],
        segs: &[(usize, u64)],
        hidden: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        let n = pairs.len();
        let t = segs.len();
        let ColdLayout {
            off_gate,
            off_up,
            off_h,
            off_down,
            off_a,
            off_seg,
            off_dst,
            off_tab,
            need,
        } = cold_layout(n, t, hidden, inter);
        self.grow_scratch(need.saturating_mul(4))?;
        let mut first = Vec::with_capacity(2 * n);
        let mut second = Vec::with_capacity(n);
        for (i, pair) in pairs.iter().enumerate() {
            first.push((pair.gate, pair.x, self.at(off_gate + i * inter)));
            first.push((pair.up, pair.x, self.at(off_up + i * inter)));
            second.push((
                pair.down,
                self.at(off_h + i * inter),
                self.at(off_down + i * hidden),
            ));
        }
        // Hệ số, mốc đoạn và con trỏ đích đi chung HtoD với bảng con trỏ GEMV.
        let mut head = vec![0f32; off_tab - off_a];
        for (slot, pair) in head.iter_mut().zip(pairs) {
            *slot = pair.scale;
        }
        let mut mark = 0u32;
        head[n] = f32::from_bits(0);
        for (s, &(count, dst)) in segs.iter().enumerate() {
            mark += count as u32;
            head[n + s + 1] = f32::from_bits(mark);
            let at = off_dst - off_a + 2 * s;
            head[at] = f32::from_bits(dst as u32);
            head[at + 1] = f32::from_bits((dst >> 32) as u32);
        }
        let plan = self.batch_tables(&[&first, &second], off_tab, Some((off_a, &head)))?;
        self.launch_batches(&first, &plan[0])?;
        self.launch_swiglu(
            self.at(off_gate),
            self.at(off_up),
            self.at(off_h),
            n * inter,
        )?;
        self.launch_batches(&second, &plan[1])?;
        self.launch_mix_seg(
            self.at(off_down),
            self.at(off_a),
            self.at(off_seg),
            self.at(off_dst),
            hidden,
            t,
        )
    }

    #[cfg(test)]
    fn moe(&mut self, job: &MoeLaunch<'_>, y: &mut [f32]) -> Result<(), GpuError> {
        if y.len() != job.hidden {
            return Err(GpuError::msg("MoE lệch kích thước"));
        }
        let y_ptr = self.moe_enqueue(job)?;
        self.finish_into(y_ptr, y)
    }

    fn moe_enqueue(&mut self, job: &MoeLaunch<'_>) -> Result<u64, GpuError> {
        let routed = job.weights.len();
        if (routed == 0 && job.shared.is_none())
            || job.gates.len() != routed
            || job.ups.len() != routed
            || job.downs.len() != routed
            || (job.x.len() != job.hidden && (job.x_dev == 0 || !job.x_dev.is_multiple_of(16)))
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "MoE lệch kích thước",
                "MoE size mismatch"
            )));
        }
        let mut gates = job.gates.to_vec();
        let mut ups = job.ups.to_vec();
        let mut downs = job.downs.to_vec();
        let mut weights = job.weights.to_vec();
        if let Some((gate, up, down)) = job.shared {
            gates.push(gate);
            ups.push(up);
            downs.push(down);
            weights.push(job.shared_gain);
        }
        let n = weights.len();
        let inter = job.intermediate;
        let hid = job.hidden;
        let off_gate = 0usize;
        let off_up = off_gate + n * inter;
        let off_h = off_up + n * inter;
        let off_down = off_h + n * inter;
        let off_y = off_down + n * hid;
        let off_a = off_y + hid;
        // Bảng con trỏ cho kernel batched: 3 u64 mỗi ma trận, căn 8 byte.
        let off_tab = (off_a + n).next_multiple_of(2);
        let need = off_tab + 2 * 3 * 3 * n;
        self.bind()?;
        self.grow_scratch(need.saturating_mul(4))?;
        // L6: `x` của MoE chính là `mixed` HC đã nằm trên card; dùng thẳng, bỏ một HtoD.
        let x_ptr = if job.x_dev != 0 && job.x_dev.is_multiple_of(16) {
            job.x_dev
        } else {
            self.grow_x(hid.saturating_mul(4))?;
            self.htod_bytes(self.x, f32_bytes(job.x))?;
            self.x
        };
        let mut first = Vec::with_capacity(2 * n);
        for i in 0..n {
            let gate = gates[i];
            let up = ups[i];
            if gate.rows != inter || gate.cols != hid || up.rows != inter || up.cols != hid {
                return Err(GpuError::msg(llmk_env::tr!(
                    "gate/up lệch hidden",
                    "gate/up do not match hidden"
                )));
            }
            first.push((gate, x_ptr, self.at(off_gate + i * inter)));
            first.push((up, x_ptr, self.at(off_up + i * inter)));
        }
        // Chỉ một FFN với hệ số 1: đầu ra của `down` đã là kết quả, không cần bảng con trỏ và bước trộn.
        if routed == 0 && weights == [1.0] {
            let down = downs[0];
            if down.rows != hid || down.cols != inter {
                return Err(GpuError::msg(llmk_env::tr!(
                    "down lệch hidden",
                    "down does not match hidden"
                )));
            }
            self.wait_copies()?;
            let (gate, up, h) = (self.at(off_gate), self.at(off_up), self.at(off_h));
            self.launch_joined(&[(gates[0], gate), (ups[0], up)], x_ptr)?;
            self.launch_swiglu(gate, up, h, inter)?;
            self.launch_kind(down, h, self.at(off_down))?;
            return Ok(self.at(off_down));
        }
        let mut second = Vec::with_capacity(n);
        for (i, down) in downs.iter().copied().enumerate() {
            if down.rows != hid || down.cols != inter {
                return Err(GpuError::msg(llmk_env::tr!(
                    "down lệch hidden",
                    "down does not match hidden"
                )));
            }
            second.push((
                down,
                self.at(off_h + i * inter),
                self.at(off_down + i * hid),
            ));
        }
        // L7: hệ số expert và bảng con trỏ đi chung một HtoD.
        let plan = self.batch_tables(&[&first, &second], off_tab, Some((off_a, &weights)))?;
        self.wait_copies()?;
        self.launch_batches(&first, &plan[0])?;
        self.launch_swiglu(
            self.at(off_gate),
            self.at(off_up),
            self.at(off_h),
            n * inter,
        )?;
        self.launch_batches(&second, &plan[1])?;
        self.launch_mix_experts(self.at(off_down), self.at(off_a), self.at(off_y), hid, n)?;
        Ok(self.at(off_y))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_gpu(
        &mut self,
        router: DevMat,
        x_dev: u64,
        tab_row: u64,
        sgate: u64,
        kinds: [DevKind; 2],
        shared: (DevMat, DevMat, DevMat),
        inter: usize,
        pending: &[(u64, [u64; 4])],
        inject: &mut [f32],
        mixed: &mut [f32],
        rb: &mut [u32; 25],
    ) -> Result<u64, GpuError> {
        let (off_mixed, rank, hc, hidden) = self.hc_shape;
        let (sg, su, sd) = shared;
        if self.hcb == 0
            || inject.len() != hc
            || mixed.len() != hidden
            || router.rows != 256
            || router.cols != hidden
            || !x_dev.is_multiple_of(16)
            || !hidden.is_multiple_of(256)
            || !inter.is_multiple_of(256)
            || sg.rows != inter
            || su.rows != inter
            || sd.rows != hidden
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "MoE GPU route lệch kích thước",
                "GPU MoE route size mismatch"
            )));
        }
        self.bind()?;
        // Ô bị xoá không cần đợi: DMA đè lên ô nhớ cũ của nó chỉ chạy sau các kernel đã đọc.
        let wait = pending.iter().any(|(_, entry)| entry[0] != 0);
        write_entries(self, pending, wait)?;
        let i9 = 9 * inter;
        let off_g = 0usize;
        let off_u = i9;
        let off_h = 2 * i9;
        let off_d = 3 * i9;
        let off_y = off_d + 9 * hidden;
        let off_a = off_y + hidden;
        let off_tg = off_a + 16;
        let off_td = off_tg + 108;
        let off_rb = off_td + 54;
        let need = off_rb + 32;
        self.grow_scratch(need.saturating_mul(4))?;
        self.grow_y(256 * 4)?;
        let logits = self.y;
        self.launch_kind(router, x_dev, logits)?;
        let (g, u, h, d) = (
            self.at(off_g),
            self.at(off_u),
            self.at(off_h),
            self.at(off_d),
        );
        // Token chạy liền: kết quả router vào bảng của token, không đọc gì ở lớp này.
        let row = self.flow_row();
        let (y, a, tg, td, rbd) = (
            self.at(off_y),
            self.at(off_a),
            self.at(off_tg),
            self.at(off_td),
            if row != 0 { row } else { self.at(off_rb) },
        );
        let mats = ExpertMats::new(kinds, shared, hidden, inter);
        self.launch_route(
            1,
            [logits, tab_row, sgate, x_dev, g, u, h, d, tg, td, a, rbd],
            (hidden, inter),
            mats.shared_ptrs(),
        )?;
        let relay = row != 0 && self.relay_on();
        if relay {
            self.relay_out(row, x_dev)?;
        }
        let hc_floats = off_mixed + hidden - rank;
        let defer = self.route_defer.get();
        if defer != 0 {
            // M3: kết quả router (100 byte) + HC (`hc_floats` f32) sang ô device của token, không đợi.
            self.dtod(defer, rbd, 100)?;
            self.dtod(
                defer + 128,
                self.hcb + (rank.saturating_mul(4) as u64),
                hc_floats.saturating_mul(4),
            )?;
        } else if row == 0 {
            read_route(self, rbd, rank, hc_floats)?;
        }
        mats.gate_up(self, tg, x_dev, g, u)?;
        self.launch_swiglu(g, u, h, i9)?;
        mats.down(self, td, h, d)?;
        self.launch_mix_experts(d, a, y, hidden, 9)?;
        if relay {
            self.relay_in(row, y)?;
        }
        if defer != 0 || row != 0 {
            return Ok(y);
        }
        // SAFETY: event vừa ghi trên stream này.
        self.event_wait(self.rb_event)?;
        // SAFETY: DtoH trước event đã xong; rb_host đủ 128 byte + `hc_floats` f32.
        let words = unsafe { std::slice::from_raw_parts(self.rb_host as *const u32, 25) };
        rb.copy_from_slice(words);
        // SAFETY: như trên.
        let hcv =
            unsafe { std::slice::from_raw_parts((self.rb_host + 128) as *const f32, hc_floats) };
        inject.copy_from_slice(&hcv[..hc]);
        mixed.copy_from_slice(&hcv[off_mixed - rank..off_mixed - rank + hidden]);
        Ok(y)
    }
}

/// Ghi các mục bảng expert đổi từ lần trước. `wait`: đợi DMA của expert mới trước.
fn write_entries(
    dev: &mut Device,
    pending: &[(u64, [u64; 4])],
    wait: bool,
) -> Result<(), GpuError> {
    if wait {
        dev.wait_copies()?;
    }
    for (addr, entry) in pending {
        let bytes: Vec<u8> = entry.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.htod_bytes(*addr, &bytes)?;
    }
    Ok(())
}

/// Xếp lệnh đọc kết quả router (100 byte) và đầu ra HC của token về host, rồi ghi event.
fn read_route(dev: &mut Device, rbd: u64, rank: usize, hc_floats: usize) -> Result<(), GpuError> {
    dev.ensure_readback(128 + hc_floats.saturating_mul(4))?;
    let stream = dev.stream as *mut c_void;
    let hc = dev.hcb + (rank.saturating_mul(4) as u64);
    for (at, src, bytes) in [(0, rbd, 100), (128, hc, hc_floats.saturating_mul(4))] {
        let to = (dev.rb_host + at) as *mut c_void;
        // SAFETY: rb_host ghim, đủ 128 byte + `hc_floats` f32; nguồn là bộ nhớ device của context;
        // cùng stream.
        dev.check(unsafe { (dev.api.dtoh_async)(to, src, bytes, stream) })?;
    }
    // SAFETY: event do ensure_readback tạo.
    dev.check(unsafe { (dev.api.event_record)(dev.rb_event as *mut c_void, stream) })
}

/// Hình dạng expert trong các bảng con trỏ của `launch_route`, và ba ma trận shared của lớp. Bảng có
/// 8 ô routed cho gate/up (`tg`) và down (`td`), ô thứ 9 là shared.
pub(super) struct ExpertMats {
    gate_up: DevMat,
    down: DevMat,
    shared: (DevMat, DevMat, DevMat),
    /// L17: shared cùng kiểu và hình dạng với routed nên chạy chung launch, ở ô thứ 9 của bảng.
    joined: bool,
}

impl ExpertMats {
    pub(super) fn new(
        kinds: [DevKind; 2],
        shared: (DevMat, DevMat, DevMat),
        hidden: usize,
        inter: usize,
    ) -> Self {
        let mat = |rows, cols, kind| DevMat {
            ptr: 0,
            rows,
            cols,
            kind,
        };
        let (sg, su, sd) = shared;
        Self {
            gate_up: mat(inter, hidden, kinds[0]),
            down: mat(hidden, inter, kinds[1]),
            shared,
            joined: sg.kind as u32 == kinds[0] as u32
                && su.kind as u32 == kinds[0] as u32
                && sd.kind as u32 == kinds[1] as u32
                && sg.cols == hidden
                && su.cols == hidden
                && sd.cols == inter,
        }
    }

    /// Con trỏ shared cho `launch_route`, 0 khi shared chạy riêng.
    pub(super) fn shared_ptrs(&self) -> [u64; 3] {
        let (sg, su, sd) = self.shared;
        if self.joined {
            [sg.ptr, su.ptr, sd.ptr]
        } else {
            [0; 3]
        }
    }

    /// Gate và up của 9 expert (8 routed, 1 shared) một token: `x` vào `g`, `u`.
    pub(super) fn gate_up(
        &self,
        dev: &mut Device,
        tg: u64,
        x: u64,
        g: u64,
        u: u64,
    ) -> Result<(), GpuError> {
        if self.joined {
            return dev.launch_q2_batch(self.gate_up, tg, tg + 144, tg + 288, 18);
        }
        let last = (8 * self.gate_up.rows * 4) as u64;
        dev.launch_q2_batch(self.gate_up, tg, tg + 144, tg + 288, 16)?;
        dev.launch_kind(self.shared.0, x, g + last)?;
        dev.launch_kind(self.shared.1, x, u + last)
    }

    /// Down của 9 expert một token: `h` vào `d`.
    pub(super) fn down(&self, dev: &mut Device, td: u64, h: u64, d: u64) -> Result<(), GpuError> {
        if self.joined {
            return dev.launch_q2_batch(self.down, td, td + 72, td + 144, 9);
        }
        let (rows, cols) = (self.down.rows, self.down.cols);
        dev.launch_q2_batch(self.down, td, td + 72, td + 144, 8)?;
        dev.launch_kind(
            self.shared.2,
            h + (8 * cols * 4) as u64,
            d + (8 * rows * 4) as u64,
        )
    }
}
