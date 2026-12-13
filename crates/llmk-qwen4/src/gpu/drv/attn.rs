//! Attention decode trên card (L11/L12): KV cache theo slot, split-K.

use super::*;

/// L12: số vị trí mỗi phần split-K của attention decode (mục tiêu).
pub(super) const ATTN_SPLIT_POS: usize = 64;

/// L12: số phần split-K tối đa.
pub(super) const ATTN_SPLIT_MAX: usize = 8;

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
}

impl Device {
    /// Đảm bảo KV cache của `slot` chứa được `need` vị trí. Cấp lại (bội 256 vị trí) thì
    /// số vị trí về 0 để `attn_kv_sync` chép lại từ bản trên host.
    pub(crate) fn attn_kv_reserve(
        &mut self,
        slot: usize,
        need: usize,
        kv_dim: usize,
    ) -> Result<(), GpuError> {
        if self.attn_kv.len() <= slot {
            self.attn_kv.resize(slot + 1, (0, 0, 0));
        }
        let (ptr, cap, _) = self.attn_kv[slot];
        if need <= cap {
            return Ok(());
        }
        let new_cap = need.next_multiple_of(256);
        let fresh = self.alloc(new_cap.saturating_mul(kv_dim).saturating_mul(8))?;
        if ptr != 0 {
            self.free_ptr(ptr);
        }
        self.attn_kv[slot] = (fresh, new_cap, 0);
        Ok(())
    }

    /// Chép các vị trí host có mà card chưa có (`k`, `v`: mọi vị trí, hàng `kv_dim`).
    pub(crate) fn attn_kv_sync(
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

    /// L11: q/k/v/indexer GEMV, norm + RoPE, ghi KV, attention decode, GEMV output — tất cả
    /// trên card. Đọc sớm (buffer ghim + event) k/v/khoá indexer mới và `inject` của HC;
    /// chỉ đợi tới đó, decode + output vẫn chạy khi host làm tiếp. Trả con trỏ output.
    pub(crate) fn attn_step(&mut self, j: &mut AttnLaunch<'_>) -> Result<u64, GpuError> {
        let head = j.head;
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
            || (j.sel.is_empty() && n_pos > crate::gpu::ATTN_MAX_POS)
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
        let off_qn = off_i + r4(mi.rows);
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
        let off_sel = off_part + j.n_q * splits * 260;
        let off_gk = off_sel + r4(j.sel.len());
        let off_gv = off_gk + j.sel.len() * kv_dim;
        let total = off_gv + j.sel.len() * kv_dim;
        self.grow_scratch(total.saturating_mul(4))?;
        self.grow_y(j.out.rows.saturating_mul(4))?;
        if !j.table.is_empty() {
            self.htod_bytes(self.at(off_tab), f32_bytes(j.table))?;
        }
        let sel_bits: Vec<f32> = j.sel.iter().map(|&p| f32::from_bits(p)).collect();
        if !sel_bits.is_empty() {
            self.htod_bytes(self.at(off_sel), f32_bytes(&sel_bits))?;
        }
        let xp = j.x_dev;
        self.launch_kind(mq, xp, self.at(off_qg))?;
        self.launch_kind(mk, xp, self.at(off_k))?;
        self.launch_kind(mv, xp, self.at(off_v))?;
        self.launch_kind(mi, xp, self.at(off_i))?;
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
        let kv_bytes = kv_dim * 4;
        let idx_bytes = mi.rows * 4;
        let inj_bytes = hc * 4;
        self.ensure_readback(2 * kv_bytes + idx_bytes + inj_bytes)?;
        let stream = self.stream as *mut c_void;
        let host = self.rb_host;
        let copies = [
            (host, kc_pos, kv_bytes),
            (host + kv_bytes, vc_pos, kv_bytes),
            (host + 2 * kv_bytes, self.at(off_i), idx_bytes),
            (
                host + 2 * kv_bytes + idx_bytes,
                self.hcb + (rank.saturating_mul(4) as u64),
                inj_bytes,
            ),
        ];
        for (dst, src, bytes) in copies {
            // SAFETY: rb_host ghim, đủ chỗ; nguồn là bộ nhớ device của context; cùng stream.
            self.check(unsafe { (self.api.dtoh_async)(dst as *mut c_void, src, bytes, stream) })?;
        }
        // SAFETY: event do ensure_readback tạo.
        self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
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
        self.launch_kind(j.out, self.at(off_att), self.y)?;
        self.attn_kv[j.slot].2 = n_pos;
        // SAFETY: event vừa ghi trên stream này.
        self.check(unsafe { (self.api.event_sync)(self.rb_event as *mut c_void) })?;
        let n_new = j.kv_new.len();
        // SAFETY: các DtoH trước event đã xong; rb_host đủ `n_new + hc` f32.
        let back = unsafe { std::slice::from_raw_parts(host as *const f32, n_new + hc) };
        j.kv_new.copy_from_slice(&back[..n_new]);
        j.inject.copy_from_slice(&back[n_new..]);
        Ok(self.y)
    }
}
