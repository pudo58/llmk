//! Attention decode trên card (L11/L12): KV cache theo slot, split-K.

use super::*;
pub(super) use llmk_consts::decoder::gpu::drv::attn::{ATTN_SPLIT_MAX, ATTN_SPLIT_POS};

/// L11: một bước attention decode trên card (xem `Device::attn_step`).
pub(crate) struct AttnLaunch<'a> {
    /// q (q|gate theo head), k, v, khoá indexer.
    pub mats: [DevMat; 4],
    pub out: DevMat,
    pub x_dev: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    /// `(sin, cos)` IMRoPE phẳng: `[s0, c0, s1, c1, ..]`.
    pub table: &'a [f32],
    pub slot: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head: usize,
    pub eps: f32,
    /// Nhận về: k (đã norm + RoPE), v, khoá indexer của vị trí mới.
    pub kv_new: &'a mut [f32],
    pub inject: &'a mut [f32],
    /// Bước 3B: vị trí được chọn (gồm vị trí mới); rỗng = mọi vị trí `0..=have`.
    pub sel: &'a [u32],
    pub direct: bool,
    pub index: Option<(DevMat, super::super::PickBlocks<'a>)>,
    /// K/V mới vào buffer của token chạy liền; `kv_new` và `inject` không được ghi, không đợi.
    pub flow: bool,
}

/// Attention decode trên card (chuẩn bị, split-K, merge).
pub(crate) trait AttnOps {
    /// Tăng theo nấc 256. G2 giữ prefix ngay trên GPU để tránh nạp lại qua PCIe.
    fn attn_kv_reserve(
        &mut self,
        slot: usize,
        need: usize,
        kv_dim: usize,
        preserve: bool,
    ) -> Result<(), GpuError>;

    /// `slot` đã có K/V trên card, và vị trí thứ `need` không còn vừa chỗ đã cấp.
    fn attn_kv_full(&self, slot: usize, need: usize) -> bool;

    /// Kiểm bit K/V còn hiệu lực ở mọi slot.
    #[cfg(test)]
    fn kv_bits(&mut self, dim: usize) -> Vec<Vec<u32>>;

    /// D5: số vị trí mỗi slot KV đang có trên card.
    fn attn_kv_lens(&self, lens: &mut Vec<usize>);

    /// D5: bỏ các vị trí ghi sau `attn_kv_lens`. Tiền tố trên card giữ nguyên nên không chép lại.
    fn attn_kv_truncate(&mut self, lens: &[usize]);

    /// Chép các vị trí host có mà card chưa có (`k`, `v`: mọi vị trí, hàng `kv_dim`).
    fn attn_kv_sync(
        &mut self,
        slot: usize,
        k: &[f32],
        v: &[f32],
        kv_dim: usize,
    ) -> Result<(), GpuError>;

    /// L11: q/k/v/indexer GEMV, norm + RoPE, ghi KV, attention decode, GEMV output — tất cả
    /// trên card. Đọc sớm (buffer ghim + event) k/v/khoá indexer mới và `inject` của HC;
    /// chỉ đợi tới đó, decode + output vẫn chạy khi host làm tiếp. Trả con trỏ output.
    fn attn_step(&mut self, j: &mut AttnLaunch<'_>) -> Result<u64, GpuError>;

    fn attn_inner(&mut self, j: &mut AttnLaunch<'_>, meta: &mut Vec<f32>) -> Result<u64, GpuError>;
}

/// Số byte phải cấp thêm để K/V của mọi lớp chứa `positions` vị trí, kể cả lúc bản cũ của một lớp còn
/// sống để chép sang. Lớp chưa cấp lần nào thì không tính được.
pub(crate) fn kv_growth(dev: &Device, positions: usize) -> u64 {
    let want = positions.next_multiple_of(256);
    let (mut grow, mut copy) = (0u64, 0u64);
    for &(ptr, cap, _) in dev.attn_kv.iter().filter(|kv| kv.1 > 0 && kv.1 < want) {
        let old = dev.mem.size_of(ptr) as u64;
        grow += old / cap as u64 * (want - cap) as u64;
        copy = copy.max(old);
    }
    grow + copy
}

impl AttnOps for Device {
    fn attn_kv_reserve(
        &mut self,
        slot: usize,
        need: usize,
        kv_dim: usize,
        preserve: bool,
    ) -> Result<(), GpuError> {
        if self.attn_kv.len() <= slot {
            self.attn_kv.resize(slot + 1, (0, 0, 0));
        }
        let (ptr, cap, have) = self.attn_kv[slot];
        if need <= cap {
            return Ok(());
        }
        let new_cap = need.next_multiple_of(256);
        let fresh = self.alloc(new_cap.saturating_mul(kv_dim).saturating_mul(8))?;
        let keep = if preserve { have } else { 0 };
        if keep > 0 {
            let row = kv_dim * 4;
            let copy = self.dtod(fresh, ptr, keep * row).and_then(|()| {
                self.dtod(
                    fresh + (new_cap * row) as u64,
                    ptr + (cap * row) as u64,
                    keep * row,
                )
            });
            if let Err(err) = copy.and(self.stream_sync()) {
                self.free_ptr(fresh);
                // R8i: lỗi sau khi đã xếp chép không được coi là thiếu VRAM để thử lại.
                return Err(super::no_retry(err));
            }
        }
        self.free_ptr(ptr);
        self.attn_kv[slot] = (fresh, new_cap, keep);
        Ok(())
    }

    fn attn_kv_full(&self, slot: usize, need: usize) -> bool {
        self.attn_kv
            .get(slot)
            .is_some_and(|&(ptr, cap, have)| ptr != 0 && have < need && need > cap)
    }

    #[cfg(test)]
    fn kv_bits(&mut self, dim: usize) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        for (p, cap, have) in self.attn_kv.clone() {
            for ptr in [p, p + (cap * dim * 4) as u64] {
                let mut values = vec![0.; have * dim];
                self.read_f32(ptr, &mut values).unwrap();
                out.push(values.into_iter().map(f32::to_bits).collect());
            }
        }
        out
    }

    fn attn_kv_lens(&self, lens: &mut Vec<usize>) {
        lens.clear();
        lens.extend(self.attn_kv.iter().map(|&(_, _, have)| have));
    }

    fn attn_kv_truncate(&mut self, lens: &[usize]) {
        for (slot, entry) in self.attn_kv.iter_mut().enumerate() {
            entry.2 = entry.2.min(lens.get(slot).copied().unwrap_or(0));
        }
    }

    fn attn_kv_sync(
        &mut self,
        slot: usize,
        k: &[f32],
        v: &[f32],
        kv_dim: usize,
    ) -> Result<(), GpuError> {
        let Some(&(ptr, cap, have)) = self.attn_kv.get(slot) else {
            return Err(GpuError::msg("KV attention chưa cấp"));
        };
        let host_n = k.len() / kv_dim.max(1);
        if ptr == 0 || host_n > cap || v.len() != k.len() {
            return Err(GpuError::msg("KV attention lệch kích thước"));
        }
        let from = if have > host_n { 0 } else { have };
        if from < host_n {
            self.bind()?;
            let row = kv_dim.saturating_mul(4) as u64;
            let span = from * kv_dim..host_n * kv_dim;
            self.htod_bytes(ptr + from as u64 * row, f32_bytes(&k[span.clone()]))?;
            self.htod_bytes(ptr + (cap + from) as u64 * row, f32_bytes(&v[span]))?;
        }
        self.attn_kv[slot].2 = host_n;
        Ok(())
    }

    fn attn_step(&mut self, j: &mut AttnLaunch<'_>) -> Result<u64, GpuError> {
        // Dữ liệu HtoD phải sống tới event cuối, kể cả khi CPU chọn block lỗi.
        let mut meta = Vec::new();
        // Vị trí, số hàng K/V và bảng RoPE đổi theo token nên attention chạy ngoài băng ghi.
        let taped = self.tape_on();
        self.tape_run(false)?;
        let run = self.attn_inner(j, &mut meta).inspect_err(|_| {
            let _ = self.stream_sync();
        });
        self.tape_run(taped)?;
        run
    }

    fn attn_inner(&mut self, j: &mut AttnLaunch<'_>, meta: &mut Vec<f32>) -> Result<u64, GpuError> {
        let head = j.head;
        let pipeline = j.index.is_some();
        let kv_dim = j.n_kv.saturating_mul(head);
        let [mq, mk, mv, mi] = j.mats;
        let Some(&(kv_ptr, cap, have)) = self.attn_kv.get(j.slot) else {
            return Err(GpuError::msg("KV attention chưa cấp"));
        };
        let n_pos = have + 1;
        let (_, rank, hc, _) = self.hc_shape;
        if head != 256
            || j.n_q == 0
            || j.n_kv == 0
            || !j.n_q.is_multiple_of(j.n_kv)
            || kv_ptr == 0
            || n_pos > cap
            || (!pipeline && j.sel.is_empty() && n_pos > ATTN_SPLIT_MAX * crate::gpu::ATTN_MAX_POS)
            || (j.direct && (j.n_q != 16 || j.n_kv != 2 || (!pipeline && j.sel.is_empty())))
            || (pipeline && (!j.direct || mi.rows != 128 || !j.sel.is_empty()))
            || j.sel.len() > ATTN_SPLIT_MAX * crate::gpu::ATTN_MAX_POS
            || j.sel.iter().any(|&p| p as usize >= n_pos)
            || mq.rows != j.n_q * head * 2
            || mk.rows != kv_dim
            || mv.rows != kv_dim
            || j.out.cols != j.n_q * head
            || j.kv_new.len() != 2 * kv_dim + mi.rows
            || j.table.len() > head
            || !j.table.len().is_multiple_of(2)
            || j.inject.len() != hc
            || self.hcb == 0
        {
            return Err(GpuError::msg("attention trên card lệch kích thước"));
        }
        self.bind()?;
        let r4 = |n: usize| n.next_multiple_of(4);
        let off_qg = 0usize;
        let off_k = r4(mq.rows);
        let off_v = off_k + r4(kv_dim);
        let off_i = off_v + r4(kv_dim);
        let query_len = if pipeline { 512 } else { 0 };
        let off_qn = off_i + r4(mi.rows) + query_len;
        let off_att = off_qn + j.n_q * head;
        let off_tab = off_att + j.n_q * head;
        // L12: split-K khi đủ vị trí; mỗi (head, phần) ghi (max, sum, pad, pad, acc[256]).
        // Bước 3B: có `sel` thì lõi chạy trên bản K/V gom gọn `n_att` hàng.
        let n_att = if j.sel.is_empty() { n_pos } else { j.sel.len() };
        let splits = n_att
            .div_ceil(ATTN_SPLIT_POS)
            .clamp(1, ATTN_SPLIT_MAX)
            .max(n_att.div_ceil(crate::gpu::ATTN_MAX_POS));
        let off_part = off_tab + r4(j.table.len().max(4));
        // Chừa đủ 8 phần ngay từ đầu để không đổi con trỏ scratch đã đưa vào graph HC.
        let reserved = if j.direct || g3_on() {
            ATTN_SPLIT_MAX
        } else {
            splits
        };
        let off_sel = off_part + j.n_q * reserved * 260;
        let off_gk = off_sel + r4(j.sel.len());
        let off_gv = off_gk + j.sel.len() * kv_dim;
        let total = if j.direct {
            off_sel + 4 + ATTN_SPLIT_MAX * crate::gpu::ATTN_MAX_POS
        } else {
            off_gv + j.sel.len() * kv_dim
        };
        self.grow_scratch(total.saturating_mul(4))?;
        self.grow_y(j.out.rows.saturating_mul(4))?;
        if !j.table.is_empty() {
            self.htod_bytes(self.at(off_tab), f32_bytes(j.table))?;
        }
        if !j.sel.is_empty() && !j.direct {
            meta.extend(j.sel.iter().map(|&p| f32::from_bits(p)));
            self.htod_bytes(self.at(off_sel), f32_bytes(meta))?;
        }
        let xp = j.x_dev;
        let kv_bytes = kv_dim * 4;
        let idx_bytes = mi.rows * 4;
        let inj_bytes = hc * 4;
        let index_bytes = idx_bytes + query_len * 4;
        self.ensure_readback(2 * kv_bytes + index_bytes + inj_bytes)?;
        let stream = self.stream as *mut c_void;
        let mut host = self.rb_host;
        let mut idx_host = host + 2 * kv_bytes;
        let inj_host = idx_host + index_bytes;
        if let Some((qi, _)) = &j.index {
            self.launch_kind(mi, xp, self.at(off_i))?;
            self.launch_kind(*qi, xp, self.at(off_i + mi.rows))?;
            // SAFETY: vùng K/Q liền nhau, không giao vùng KV và inject phía dưới.
            self.check(unsafe {
                (self.api.dtoh_async)(idx_host as *mut c_void, self.at(off_i), index_bytes, stream)
            })?;
            // SAFETY: rb_event thuộc context này, ghi trước các projection chính.
            self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
        }
        self.launch_kind(mq, xp, self.at(off_qg))?;
        self.launch_kind(mk, xp, self.at(off_k))?;
        self.launch_kind(mv, xp, self.at(off_v))?;
        if !pipeline && mi.rows > 0 {
            self.launch_kind(mi, xp, self.at(off_i))?;
        }
        let row = kv_dim.saturating_mul(4) as u64;
        let kc_all = kv_ptr;
        let vc_all = kv_ptr + cap as u64 * row;
        let kc_pos = kc_all + have as u64 * row;
        let vc_pos = vc_all + have as u64 * row;
        {
            let mut pqg = self.at(off_qg);
            let mut pk = self.at(off_k);
            let mut pv = self.at(off_v);
            let mut pqw = j.q_norm;
            let mut pkw = j.k_norm;
            let mut ptab = self.at(off_tab);
            let mut phalf = (j.table.len() / 2) as u32;
            let mut pqo = self.at(off_qn);
            let mut pko = kc_pos;
            let mut pvo = vc_pos;
            let mut peps = j.eps;
            let mut pnq = j.n_q as u32;
            let mut args = [
                std::ptr::addr_of_mut!(pqg).cast::<c_void>(),
                std::ptr::addr_of_mut!(pk).cast::<c_void>(),
                std::ptr::addr_of_mut!(pv).cast::<c_void>(),
                std::ptr::addr_of_mut!(pqw).cast::<c_void>(),
                std::ptr::addr_of_mut!(pkw).cast::<c_void>(),
                std::ptr::addr_of_mut!(ptab).cast::<c_void>(),
                std::ptr::addr_of_mut!(phalf).cast::<c_void>(),
                std::ptr::addr_of_mut!(pqo).cast::<c_void>(),
                std::ptr::addr_of_mut!(pko).cast::<c_void>(),
                std::ptr::addr_of_mut!(pvo).cast::<c_void>(),
                std::ptr::addr_of_mut!(peps).cast::<c_void>(),
                std::ptr::addr_of_mut!(pnq).cast::<c_void>(),
            ];
            self.enqueue(
                self.kernels[K_ATTN_PREP],
                (j.n_q + j.n_kv) as u32,
                256,
                &mut args,
            )?;
        }
        if j.flow {
            let floats = 2 * kv_dim + if pipeline { 0 } else { mi.rows };
            host = self.flow_kv(j.slot, floats)?;
            if !pipeline {
                idx_host = host + 2 * kv_bytes;
            }
        }
        let copies = [
            (host, kc_pos, kv_bytes),
            (host + kv_bytes, vc_pos, kv_bytes),
            (
                idx_host,
                self.at(off_i),
                if pipeline { 0 } else { idx_bytes },
            ),
            (
                inj_host,
                self.hcb + (rank.saturating_mul(4) as u64),
                if j.flow { 0 } else { inj_bytes },
            ),
        ];
        for (dst, src, bytes) in copies {
            if bytes == 0 {
                continue;
            }
            // SAFETY: rb_host ghim, đủ chỗ; nguồn là bộ nhớ device của context; cùng stream.
            self.check(unsafe { (self.api.dtoh_async)(dst as *mut c_void, src, bytes, stream) })?;
        }
        if j.direct {
            let selected = if let Some((_, pick)) = &mut j.index {
                // SAFETY: sau event đầu, chỉ vùng KV và inject có thể còn đang ghi.
                self.event_wait(self.rb_event)?;
                // SAFETY: DtoH K/Q đã xong, vùng này được cấp bởi ensure_readback.
                let buf =
                    unsafe { std::slice::from_raw_parts(idx_host as *const f32, index_bytes / 4) };
                let (k, q) = buf.split_at(mi.rows);
                pick(q, k).map_err(GpuError::msg)?
            } else {
                j.sel.to_vec()
            };
            if selected.is_empty() {
                return Err(GpuError::msg("thiếu vị trí attention sparse"));
            }
            // Chuỗi dài: `selected` là ô trong vùng của lớp, không phải vị trí.
            let last = if self.long_on() { cap - 1 } else { have };
            super::dense::attention_metadata(meta, last, &[selected])?;
            self.htod_bytes(self.at(off_sel), f32_bytes(meta))?;
        }
        if !j.flow {
            // SAFETY: event do ensure_readback tạo.
            self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
        }
        if self.long_on() {
            self.long_fill(j.slot, kc_all, vc_all)?;
        }
        if j.direct {
            self.attention_core_rows(
                1,
                self.at(off_qn),
                kc_all,
                vc_all,
                self.at(off_part),
                self.at(off_sel),
                self.at(off_qg),
                self.at(off_att),
                super::dense::AttnRowMode::Base,
            )?;
        } else {
            let (kc, vc) = if j.sel.is_empty() {
                (kc_all, vc_all)
            } else {
                let mut pk = kc_all;
                let mut pv = vc_all;
                let mut psel = self.at(off_sel);
                let mut pdk = self.at(off_gk);
                let mut pdv = self.at(off_gv);
                let mut pkvd = kv_dim as u32;
                let mut args = [
                    std::ptr::addr_of_mut!(pk).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pv).cast::<c_void>(),
                    std::ptr::addr_of_mut!(psel).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pdk).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pdv).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pkvd).cast::<c_void>(),
                ];
                self.enqueue(
                    self.kernels[K_ATTN_GATHER],
                    j.sel.len() as u32,
                    256,
                    &mut args,
                )?;
                (self.at(off_gk), self.at(off_gv))
            };
            {
                let mut pq = self.at(off_qn);
                let mut pk = kc;
                let mut pv = vc;
                let mut pg = self.at(off_qg);
                let mut po = self.at(off_att);
                let mut pnpos = n_att as u32;
                let mut pkvd = kv_dim as u32;
                let mut pgroup = (j.n_q / j.n_kv) as u32;
                let mut pscale = 1.0 / (head as f32).sqrt();
                let mut args = [
                    std::ptr::addr_of_mut!(pq).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pk).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pv).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pg).cast::<c_void>(),
                    std::ptr::addr_of_mut!(po).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pnpos).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pkvd).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pgroup).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
                ];
                if splits == 1 {
                    self.enqueue(self.kernels[K_ATTN_DEC], j.n_q as u32, 256, &mut args)?;
                }
            }
            if splits > 1 {
                let mut pq = self.at(off_qn);
                let mut pk = kc;
                let mut pv = vc;
                let mut ppart = self.at(off_part);
                let mut pnpos = n_att as u32;
                let mut pkvd = kv_dim as u32;
                let mut pgroup = (j.n_q / j.n_kv) as u32;
                let mut pscale = 1.0 / (head as f32).sqrt();
                let mut pchunk = n_att.div_ceil(splits) as u32;
                let mut args = [
                    std::ptr::addr_of_mut!(pq).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pk).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pv).cast::<c_void>(),
                    std::ptr::addr_of_mut!(ppart).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pnpos).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pkvd).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pgroup).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pchunk).cast::<c_void>(),
                ];
                self.enqueue_2d(
                    self.kernels[K_ATTN_PART],
                    j.n_q as u32,
                    splits as u32,
                    256,
                    &mut args,
                )?;
                let mut ppart = self.at(off_part);
                let mut pg = self.at(off_qg);
                let mut po = self.at(off_att);
                let mut pns = splits as u32;
                let mut args = [
                    std::ptr::addr_of_mut!(ppart).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pg).cast::<c_void>(),
                    std::ptr::addr_of_mut!(po).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pns).cast::<c_void>(),
                ];
                self.enqueue(self.kernels[K_ATTN_MERGE], j.n_q as u32, 256, &mut args)?;
            }
        }
        self.launch_kind(j.out, self.at(off_att), self.y)?;
        self.attn_kv[j.slot].2 = n_pos;
        if j.flow {
            return Ok(self.y);
        }
        // SAFETY: event vừa ghi trên stream này.
        self.event_wait(self.rb_event)?;
        let n_new = j.kv_new.len();
        // SAFETY: event cuối xác nhận đủ KV, K indexer, Q tùy chọn và inject.
        let back =
            unsafe { std::slice::from_raw_parts(host as *const f32, n_new + query_len + hc) };
        j.kv_new.copy_from_slice(&back[..n_new]);
        j.inject.copy_from_slice(&back[n_new + query_len..]);
        Ok(self.y)
    }
}
