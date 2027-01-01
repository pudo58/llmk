//! Lô tiếp sức: `n` token của một lượt kiểm đi cùng nhau từng lớp, không đợi host.
//!
//! Trọng số dense nhân cả lô trong một GEMM. Phần tuần tự (trạng thái DeltaNet, K/V) chạy lần lượt
//! theo token, cùng kernel với bước một token nên trùng bit. Mọi vùng nằm ở địa chỉ cố định, nên
//! lệnh của các lượt cùng `n` giống nhau và chạy bằng graph (`tape.rs`).

use super::attn_relay::StorePtrs;
use super::dense::AttnRowMode;
use super::ops::*;
use super::{AttnRelay, DevKind, DevMat, Device, FlowDelta, GpuError};
use llmk_consts::decoder::gpu::drv::attn::{ATTN_SPLIT_MAX, DENSE_MAX};
use llmk_consts::decoder::gpu::drv::lot::{ATTN_WORK, DELTA_WORK};
use llmk_consts::decoder::gpu::drv::relay::{PICK_META, PICK_WORDS, RELAY_SPINS};
use llmk_consts::decoder::gpu::kernel::{
    K_FLOW_GATE, K_HCB_COMB, K_HCB_MIX, K_HCB_RMS, K_PICK_IN, K_PICK_OUT,
};

/// Bố cục vùng của lô, địa chỉ trên card. Mỗi mảng có `n` hàng liền nhau.
#[derive(Clone, Copy, Default)]
pub(crate) struct LotAt {
    /// Residual `[hc, hidden]`.
    pub res: u64,
    /// Con trỏ residual từng hàng, rồi `n` cờ 0.
    table: u64,
    flags: u64,
    xn: u64,
    down: u64,
    pack: u64,
    up: u64,
    /// Đầu vào của khối (`mixed` của HC).
    pub x: u64,
    inject: u64,
    gain: u64,
    /// Đầu ra của khối.
    pub y: u64,
    /// Vùng tạm của khối: DeltaNet và attention thay nhau dùng.
    work: u64,
}

#[derive(Default)]
pub(crate) struct Lot {
    base: u64,
    shape: [usize; 4],
    pub at: LotAt,
}

/// Trọng số HC của một lớp.
#[derive(Clone, Copy)]
pub(crate) struct LotHc {
    pub norm: u64,
    pub down: DevMat,
    pub up: DevMat,
    pub eps: f32,
}

/// Trọng số MoE của một lớp, như `moe_gpu`.
pub(crate) struct LotMoe {
    pub router: DevMat,
    pub tab_row: u64,
    pub sgate: u64,
    pub kinds: [DevKind; 2],
    pub shared: (DevMat, DevMat, DevMat),
}

pub(crate) trait LotOps {
    /// Vùng cho `n` token. Trả bố cục; residual do caller ghi vào `res`.
    fn lot_open(&mut self, n: usize, shape: (usize, usize, usize)) -> Result<LotAt, GpuError>;

    /// HC của cả lô vào `x`, và gain của combine kế vào `gain` khi `with_inject`.
    fn lot_hc(&mut self, w: &LotHc, with_inject: bool) -> Result<(), GpuError>;

    /// Gain HC của từng token; `delta` là `(ba, dt, a, đầu ra)` của token đầu khi có cổng DeltaNet.
    fn lot_gate(&self, delta: Option<([u64; 4], usize)>) -> Result<(), GpuError>;

    /// `R += y * gain` cho cả lô.
    fn lot_combine(&self) -> Result<(), GpuError>;

    /// DeltaNet của cả lô vào `y`. `saves[t] = (S, conv)`: chỗ lưu trạng thái sau token `t`.
    fn lot_delta(&mut self, l: &FlowDelta, saves: &[[u64; 2]]) -> Result<(), GpuError>;

    /// Attention của cả lô vào `y`; `tables[t]` là bảng RoPE của token `t`.
    fn lot_attn(
        &mut self,
        j: &AttnRelay<'_>,
        tables: &[Vec<f32>],
        slots: usize,
    ) -> Result<(), GpuError>;

    /// MoE của cả lô vào `y`; hàng router của token `t` là hàng `layer * n + t`.
    fn lot_moe(&mut self, w: &LotMoe, layer: usize) -> Result<(), GpuError>;

    /// `y[t] = mat · x[t]` cho `n` hàng: một GEMM khi `mat` là Q4_K/Q6_K, không thì từng hàng.
    fn lot_mul(&self, mat: DevMat, x: u64, y: u64, n: usize) -> Result<(), GpuError>;

    /// Đầu ra HC gần nhất của cả lô, `[n, hidden]`.
    fn lot_x(&self) -> u64;

    /// Ghi các ô bảng expert đang chờ, như đầu `moe_gpu`.
    fn etab_write(&self, pending: &[(u64, [u64; 4])]) -> Result<(), GpuError>;

    fn lot_free(&mut self);
}

impl LotOps for Device {
    fn lot_open(
        &mut self,
        n: usize,
        (hc, hidden, rank): (usize, usize, usize),
    ) -> Result<LotAt, GpuError> {
        let shape = [n, hc, hidden, rank];
        if self.lot.base != 0 && self.lot.shape == shape {
            return Ok(self.lot.at);
        }
        self.bind()?;
        self.stream_sync()?;
        self.lot_free();
        let width = hc * hidden;
        let pad = |floats: usize| (n * floats * 4).next_multiple_of(256);
        let sizes = [
            pad(width),
            pad(2),
            pad(1),
            pad(width),
            pad(rank + hc),
            pad(rank),
            pad(width),
            pad(hidden),
            pad(hc),
            pad(hc),
            pad(hidden),
            pad(DELTA_WORK.max(ATTN_WORK)) + 16 * ATTN_SPLIT_MAX * 260 * 4,
        ];
        let base = self.alloc(sizes.iter().sum())?;
        let mut next = base;
        let [
            res,
            table,
            flags,
            xn,
            down,
            pack,
            up,
            x,
            inject,
            gain,
            y,
            work,
        ] = sizes.map(|size| {
            let at = next;
            next += size as u64;
            at
        });
        let at = LotAt {
            res,
            table,
            flags,
            xn,
            down,
            pack,
            up,
            x,
            inject,
            gain,
            y,
            work,
        };
        let rows: Vec<u8> = (0..n)
            .flat_map(|t| (res + (t * width * 4) as u64).to_le_bytes())
            .collect();
        self.lot.base = base;
        self.htod_bytes(table, &rows)?;
        self.memset_zero(flags, n * 4)?;
        self.lot.shape = shape;
        self.lot.at = at;
        Ok(at)
    }

    fn lot_hc(&mut self, w: &LotHc, with_inject: bool) -> Result<(), GpuError> {
        let [n, hc, hidden, rank] = self.lot.shape;
        let width = hc * hidden;
        let rows = if with_inject { rank + hc } else { rank };
        let quant = |m: DevMat| matches!(m.kind, DevKind::Q4 | DevKind::Q6);
        if n == 0
            || (w.down.rows, w.down.cols, w.up.rows, w.up.cols) != (rows, width, width, rank)
            || !quant(w.down)
            || !quant(w.up)
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "HC của lô lệch kích thước",
                "HC batch size mismatch"
            )));
        }
        self.bind()?;
        let a = self.lot.at;
        let scale = 1.0 / hc as f32;
        let (mut table, mut norm, mut xn) = (a.table, w.norm, a.xn);
        let (mut len, mut eps, mut wide) = (hidden as u32, w.eps, width as u32);
        self.enqueue_2d(
            self.kernels[K_HCB_RMS],
            hc as u32,
            n as u32,
            256,
            &mut args![table, norm, xn, len, eps, wide],
        )?;
        self.launch_q2_multi(w.down, a.xn, a.down, n)?;
        self.launch_hcb_ss(a.down, a.pack, a.inject, rows, rank, hc, n * rows, scale)?;
        self.launch_q2_multi(w.up, a.pack, a.up, n)?;
        let (mut xn, mut gate, mut out) = (a.xn, a.up, a.x);
        let (mut len, mut streams, mut scale) = (hidden as u32, hc as u32, scale);
        let (mut wide, mut stride) = (width as u32, hidden as u32);
        self.enqueue_2d(
            self.kernels[K_HCB_MIX],
            (hidden as u32).div_ceil(256),
            n as u32,
            256,
            &mut args![xn, gate, out, len, streams, scale, wide, stride],
        )
    }

    fn lot_gate(&self, delta: Option<([u64; 4], usize)>) -> Result<(), GpuError> {
        let [n, hc, ..] = self.lot.shape;
        let ([ba, mut dt, mut a, out], n_v) = delta.unwrap_or(([0; 4], 0));
        let mut heads = n_v as u32;
        let mut streams = hc as u32;
        let block = (n_v + hc).next_multiple_of(32) as u32;
        for t in 0..n as u64 {
            let step = |base: u64, floats: usize| match base {
                0 => 0,
                base => base + t * (floats * 4) as u64,
            };
            let (mut ba, mut out) = (step(ba, 2 * n_v), step(out, 2 * n_v));
            let mut inject = step(self.lot.at.inject, hc);
            let mut gain = step(self.lot.at.gain, hc);
            self.enqueue(
                self.kernels[K_FLOW_GATE],
                1,
                block,
                &mut args![ba, dt, a, out, inject, gain, heads, streams],
            )?;
        }
        Ok(())
    }

    fn lot_combine(&self) -> Result<(), GpuError> {
        let [n, hc, hidden, _] = self.lot.shape;
        let a = self.lot.at;
        let (mut table, mut src, mut extra) = (a.table, a.y, 0u64);
        let (mut flags, mut gain) = (a.flags, a.gain);
        let (mut len, mut total) = (hidden as u32, (hc * hidden) as u32);
        self.enqueue_2d(
            self.kernels[K_HCB_COMB],
            total.div_ceil(128),
            n as u32,
            128,
            &mut args![table, src, extra, flags, gain, len, total],
        )
    }

    fn lot_delta(&mut self, l: &FlowDelta, saves: &[[u64; 2]]) -> Result<(), GpuError> {
        let [n, _, hidden, _] = self.lot.shape;
        let (n_v, n_qk, d) = (l.n_v, l.n_qk, l.d);
        if (l.channels, l.k, n_qk, n_v, d) != (8192, 4, 16, 32, 128)
            || (l.qkv.rows, l.beta.rows, l.proj.rows, l.proj.cols) != (12_288, 64, hidden, 4096)
            || saves.len() + 1 != n
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "DeltaNet của lô lệch kích thước",
                "DeltaNet batch size mismatch"
            )));
        }
        self.bind()?;
        let a = self.lot.at;
        let part = |floats: usize| (n * floats * 4) as u64;
        let ba = a.work;
        let gb = ba + part(64);
        let qkv = gb + part(64);
        let o = qkv + part(12_288);
        let row = |base: u64, t: usize, floats: usize| base + (t * floats * 4) as u64;
        self.launch_q2_multi(l.beta, a.x, ba, n)?;
        self.lot_gate(Some(([ba, l.dt, l.a, gb], n_v)))?;
        self.launch_q2_multi(l.qkv, a.x, qkv, n)?;
        let state_bytes = n_v * d * d * 4;
        let hist_bytes = l.channels * (l.k - 1) * 4;
        for t in 0..n {
            let y = row(qkv, t, 12_288);
            let at = |heads: usize| y + (heads * d * 4) as u64;
            let g = row(gb, t, 64);
            self.delta_fused(y, l.hist, l.conv, l.eps)?;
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
                row(o, t, 4096),
            )?;
            if let Some(&[state, hist]) = saves.get(t) {
                self.dtod(state, l.state, state_bytes)?;
                self.dtod(hist, l.hist, hist_bytes)?;
            }
        }
        self.launch_q2_multi(l.proj, o, a.y, n)
    }

    fn lot_attn(
        &mut self,
        j: &AttnRelay<'_>,
        tables: &[Vec<f32>],
        slots: usize,
    ) -> Result<(), GpuError> {
        let [n, _, hidden, _] = self.lot.shape;
        let [mq, mk, mv, mi] = j.mats;
        let Some(&(kv, cap, have)) = self.attn_kv.get(j.slot) else {
            return Err(GpuError::msg(llmk_env::tr!(
                "KV attention chưa cấp",
                "attention KV is not allocated"
            )));
        };
        if kv == 0
            || have + n > cap
            || tables.len() != n
            || (mq.rows, mk.rows, mv.rows, j.out.cols, j.out.rows) != (8192, 512, 512, 4096, hidden)
            || !matches!(mi.rows, 0 | 128)
            || j.pick.is_some_and(|q| q.rows != 512 || mi.rows != 128)
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "attention của lô lệch kích thước",
                "attention batch size mismatch"
            )));
        }
        self.bind()?;
        let a = self.lot.at;
        let mut next = a.work;
        let [qg, k, v, key, query, sent, new, qn, att, sel, part] = [
            8_192, 512, 512, 128, 512, PICK_WORDS, 1_024, 4_096, 4_096, PICK_META, 0,
        ]
        .map(|floats| {
            let at = next;
            next += (n * floats * 4) as u64;
            at
        });
        let row = |base: u64, t: usize, floats: usize| base + (t * floats * 4) as u64;
        // Vị trí và bảng RoPE của mọi token lên card trước, để không cắt đôi băng ghi.
        let cells = (0..n)
            .map(|t| self.relay_token(t, have + t, &tables[t]))
            .collect::<Result<Vec<_>, _>>()?;
        if mi.rows > 0 {
            self.lot_mul(mi, a.x, key, n)?;
        }
        if let Some(q) = j.pick {
            self.lot_mul(q, a.x, query, n)?;
            for (t, cell) in cells.iter().enumerate() {
                let mut src = row(sent, t, PICK_WORDS);
                self.dtod(src, row(key, t, 128), 512)?;
                self.dtod(src + 512, row(query, t, 512), 2048)?;
                let mut slot = self.relay_pick(t * slots + j.slot, true)?;
                let mut seq = cell.seq;
                self.enqueue(self.kernels[K_PICK_OUT], 1, 256, &mut args![src, slot, seq])?;
            }
        }
        self.lot_mul(mq, a.x, qg, n)?;
        self.lot_mul(mk, a.x, k, n)?;
        self.lot_mul(mv, a.x, v, n)?;
        let (kc, vc) = (kv, kv + cap as u64 * 2048);
        for (t, cell) in cells.iter().enumerate() {
            let at = StorePtrs {
                qg: row(qg, t, 8_192),
                k: row(k, t, 512),
                v: row(v, t, 512),
                qn: row(qn, t, 4_096),
                new: row(new, t, 1_024),
                key: row(key, t, 128),
            };
            self.attn_relay_store(j, at, [kc, vc], cell.pos, cell.table)?;
        }
        for (t, cell) in cells.iter().enumerate() {
            let list = if j.pick.is_some() {
                let mut slot = self.relay_pick(t * slots + j.slot, false)?;
                let mut dst = row(sel, t, PICK_META);
                let mut seq = cell.seq;
                let mut limit = RELAY_SPINS;
                self.enqueue(
                    self.kernels[K_PICK_IN],
                    1,
                    512,
                    &mut args![slot, dst, seq, limit],
                )?;
                dst
            } else if have + t < DENSE_MAX {
                cell.head
            } else {
                return Err(GpuError::msg(llmk_env::tr!(
                    "chuỗi quá dài để nhìn mọi vị trí",
                    "sequence is too long to attend to all positions"
                )));
            };
            self.attention_core_rows(
                1,
                row(qn, t, 4_096),
                kc,
                vc,
                part,
                list,
                row(qg, t, 8_192),
                row(att, t, 4_096),
                AttnRowMode::Base,
            )?;
        }
        self.attn_kv[j.slot].2 = have + n;
        self.lot_mul(j.out, att, a.y, n)
    }

    fn lot_moe(&mut self, w: &LotMoe, layer: usize) -> Result<(), GpuError> {
        let [n, _, hidden, _] = self.lot.shape;
        let (sg, su, sd) = w.shared;
        let inter = sg.rows;
        let same = |a: DevKind, b: DevKind| a as u32 == b as u32;
        if w.router.rows != 256
            || (su.rows, sd.rows, sg.cols, su.cols, sd.cols)
                != (inter, hidden, hidden, hidden, inter)
            || !same(sg.kind, w.kinds[0])
            || !same(su.kind, w.kinds[0])
            || !same(sd.kind, w.kinds[1])
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "MoE của lô lệch kích thước",
                "MoE batch size mismatch"
            )));
        }
        self.bind()?;
        let a = self.lot.at;
        let (i9, d9) = (9 * inter, 9 * hidden);
        let off_u = n * i9;
        let off_h = 2 * n * i9;
        let off_d = 3 * n * i9;
        let off_a = off_d + n * d9;
        let off_tg = off_a + n * 16;
        let off_td = off_tg + n * 108;
        self.grow_scratch((off_td + n * 54) * 4)?;
        self.grow_y(n * 256 * 4)?;
        let row = |base: u64, t: usize, floats: usize| base + (t * floats * 4) as u64;
        for t in 0..n {
            self.launch_kind(w.router, row(a.x, t, hidden), row(self.y, t, 256))?;
        }
        self.flow_route(Some(layer * n))?;
        let rows = self.flow_row();
        self.flow_route(None)?;
        self.launch_route(
            n,
            [
                self.y,
                w.tab_row,
                w.sgate,
                a.x,
                self.at(0),
                self.at(off_u),
                self.at(off_h),
                self.at(off_d),
                self.at(off_tg),
                self.at(off_td),
                self.at(off_a),
                rows,
            ],
            (hidden, inter),
            [sg.ptr, su.ptr, sd.ptr],
        )?;
        for t in 0..n {
            self.relay_out(row(rows, t, 32), row(a.x, t, hidden))?;
        }
        let mat = |rows, cols, kind| DevMat {
            ptr: 0,
            rows,
            cols,
            kind,
        };
        for t in 0..n {
            let tab = self.at(off_tg + t * 108);
            let gate_up = mat(inter, hidden, w.kinds[0]);
            self.launch_q2_batch(gate_up, tab, tab + 144, tab + 288, 18)?;
        }
        self.launch_swiglu(self.at(0), self.at(off_u), self.at(off_h), n * i9)?;
        for t in 0..n {
            let tab = self.at(off_td + t * 54);
            let down = mat(hidden, inter, w.kinds[1]);
            self.launch_q2_batch(down, tab, tab + 72, tab + 144, 9)?;
            let (d, scale) = (self.at(off_d + t * d9), self.at(off_a + t * 16));
            self.launch_mix_experts(d, scale, row(a.y, t, hidden), hidden, 9)?;
        }
        for t in 0..n {
            self.relay_in(row(rows, t, 32), row(a.y, t, hidden))?;
        }
        Ok(())
    }

    fn lot_mul(&self, mat: DevMat, x: u64, y: u64, n: usize) -> Result<(), GpuError> {
        if matches!(mat.kind, DevKind::Q4 | DevKind::Q6) {
            return self.launch_q2_multi(mat, x, y, n);
        }
        for t in 0..n {
            let (x, y) = (x + (t * mat.cols * 4) as u64, y + (t * mat.rows * 4) as u64);
            self.launch_kind(mat, x, y)?;
        }
        Ok(())
    }

    fn lot_x(&self) -> u64 {
        self.lot.at.x
    }

    fn etab_write(&self, pending: &[(u64, [u64; 4])]) -> Result<(), GpuError> {
        if pending.iter().any(|(_, entry)| entry[0] != 0) {
            self.wait_copies()?;
        }
        for (addr, entry) in pending {
            let bytes: Vec<u8> = entry.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.htod_bytes(*addr, &bytes)?;
        }
        Ok(())
    }

    fn lot_free(&mut self) {
        let old = std::mem::take(&mut self.lot);
        self.free_ptr(old.base);
    }
}
