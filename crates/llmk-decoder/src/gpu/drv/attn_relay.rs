//! Attention của token tiếp sức: không đợi host, và lệnh của mọi token giống hệt nhau.
//!
//! Vị trí, bảng RoPE và header của lõi nằm trong một ô trên card, ghi một lần mỗi token. K/V mới ra
//! vùng tạm cố định rồi `kv_put` đưa vào đúng hàng. Khi attention là sparse, card gửi query và
//! khoá indexer qua hộp thư, luồng CPU chọn khối và trả danh sách vị trí (`pick_out`, `pick_in`).

use super::dense::{AttnRowMode, attention_metadata};
use super::ops::*;
use super::{DevMat, Device, GpuError, f32_bytes};
use llmk_consts::decoder::gpu::drv::attn::{ATTN_SPLIT_MAX, DENSE_MAX};
use llmk_consts::decoder::gpu::drv::relay::{PICK_META, PICK_WORDS, RELAY_SPINS};
use llmk_consts::decoder::gpu::kernel::{K_ATTN_PREP, K_KV_PUT, K_PICK_IN, K_PICK_OUT};

/// Trọng số và vị trí của một lớp attention 16 head query, 2 head K/V, mỗi head 256.
pub(crate) struct AttnRelay<'a> {
    /// q kèm cổng, k, v, khoá indexer (0 hàng khi model không có indexer).
    pub mats: [DevMat; 4],
    pub out: DevMat,
    /// Query của indexer: có thì CPU chọn khối, không thì nhìn mọi vị trí.
    pub pick: Option<DevMat>,
    pub x: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub table: &'a [f32],
    pub slot: usize,
    pub eps: f32,
}

pub(crate) trait AttnRelayOps {
    /// Xếp attention của token mới, trả đầu ra. K/V mới (và khoá indexer khi không có `pick`) về
    /// buffer ghim của token như `attn_step`.
    fn attn_relay(&mut self, j: &AttnRelay<'_>) -> Result<u64, GpuError>;
}

impl AttnRelayOps for Device {
    fn attn_relay(&mut self, j: &AttnRelay<'_>) -> Result<u64, GpuError> {
        let [mq, mk, mv, mi] = j.mats;
        let Some(&(kv, cap, have)) = self.attn_kv.get(j.slot) else {
            return Err(GpuError::msg(llmk_env::tr!(
                "KV attention chưa cấp",
                "attention KV not allocated"
            )));
        };
        if kv == 0
            || have >= cap
            || (mq.rows, mk.rows, mv.rows, j.out.cols) != (8192, 512, 512, 4096)
            || !matches!(mi.rows, 0 | 128)
            || j.pick.is_some_and(|q| q.rows != 512 || mi.rows != 128)
            || j.table.len() > 256
            || !j.table.len().is_multiple_of(2)
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "attention tiếp sức lệch kích thước",
                "relay attention size mismatch"
            )));
        }
        self.bind()?;
        let (qg, k, v) = (0, 8192, 8192 + 512);
        let idx = v + 512;
        let kn = idx + PICK_WORDS;
        let qn = kn + 1024;
        let att = qn + 4096;
        let part = att + 4096;
        let sel = part + 16 * ATTN_SPLIT_MAX * 260;
        self.grow_scratch((sel + PICK_META) * 4)?;
        self.grow_y(j.out.rows * 4)?;
        let cell = self.relay_token(0, have, j.table)?;
        if mi.rows > 0 {
            self.launch_kind(mi, j.x, self.at(idx))?;
        }
        if let Some(q) = j.pick {
            self.launch_kind(q, j.x, self.at(idx + mi.rows))?;
            let mut src = self.at(idx);
            let mut slot = self.relay_pick(j.slot, true)?;
            let mut seq = cell.seq;
            self.enqueue(self.kernels[K_PICK_OUT], 1, 256, &mut args![src, slot, seq])?;
        }
        self.launch_kind(mq, j.x, self.at(qg))?;
        self.launch_kind(mk, j.x, self.at(k))?;
        self.launch_kind(mv, j.x, self.at(v))?;
        let (kc, vc) = (kv, kv + cap as u64 * 2048);
        let at = StorePtrs {
            qg: self.at(qg),
            k: self.at(k),
            v: self.at(v),
            qn: self.at(qn),
            new: self.at(kn),
            key: self.at(idx),
        };
        self.attn_relay_store(j, at, [kc, vc], cell.pos, cell.table)?;
        let sel = if j.pick.is_some() {
            let mut slot = self.relay_pick(j.slot, false)?;
            let mut dst = self.at(sel);
            let mut seq = cell.seq;
            let mut limit = RELAY_SPINS;
            self.enqueue(
                self.kernels[K_PICK_IN],
                1,
                512,
                &mut args![slot, dst, seq, limit],
            )?;
            if self.long_on() {
                self.long_fill(j.slot, kc, vc)?;
            }
            self.at(sel)
        } else if have < DENSE_MAX {
            cell.head
        } else {
            return Err(GpuError::msg(llmk_env::tr!(
                "chuỗi quá dài để nhìn mọi vị trí",
                "sequence too long to attend to every position"
            )));
        };
        self.attention_core_rows(
            1,
            self.at(qn),
            kc,
            vc,
            self.at(part),
            sel,
            self.at(qg),
            self.at(att),
            AttnRowMode::Base,
        )?;
        self.launch_kind(j.out, self.at(att), self.y)?;
        self.attn_kv[j.slot].2 = have + 1;
        Ok(self.y)
    }
}

impl AttnRelay<'_> {
    /// Header của lõi khi nhìn mọi vị trí `0..=have`.
    pub(super) fn head(have: usize) -> Result<[u8; 16], GpuError> {
        let mut meta = Vec::new();
        attention_metadata(&mut meta, have, &[Vec::new()])?;
        let mut out = [0; 16];
        out.copy_from_slice(f32_bytes(&meta));
        Ok(out)
    }
}

/// Địa chỉ trên card của một token: q kèm cổng, k, v thô, rồi q, `[K | V]` đã chuẩn hoá và khoá
/// indexer.
#[derive(Clone, Copy)]
pub(crate) struct StorePtrs {
    pub qg: u64,
    pub k: u64,
    pub v: u64,
    pub qn: u64,
    pub new: u64,
    pub key: u64,
}

pub(crate) trait AttnStoreOps {
    /// RMS, RoPE cho query và K, rồi ghi K/V mới vào hàng của token và về buffer ghim.
    fn attn_relay_store(
        &mut self,
        j: &AttnRelay<'_>,
        at: StorePtrs,
        kv: [u64; 2],
        pos: u64,
        table: u64,
    ) -> Result<(), GpuError>;
}

impl AttnStoreOps for Device {
    fn attn_relay_store(
        &mut self,
        j: &AttnRelay<'_>,
        at: StorePtrs,
        [mut kc, mut vc]: [u64; 2],
        mut pos: u64,
        mut table: u64,
    ) -> Result<(), GpuError> {
        let (mut qg, mut k, mut v) = (at.qg, at.k, at.v);
        let (mut qw, mut kw) = (j.q_norm, j.k_norm);
        let mut half = (j.table.len() / 2) as u32;
        let (mut qn, mut new_k, mut new_v) = (at.qn, at.new, at.new + 2048);
        let (mut eps, mut heads) = (j.eps, 16u32);
        self.enqueue(
            self.kernels[K_ATTN_PREP],
            18,
            256,
            &mut args![qg, k, v, qw, kw, table, half, qn, new_k, new_v, eps, heads],
        )?;
        // Khoá indexer chỉ về cùng K/V khi CPU chưa nhận nó qua hộp thư.
        let key = if j.pick.is_some() { 0 } else { j.mats[3].rows };
        let mut host = self.flow_kv(j.slot, 1024 + key, false)? as u64;
        let mut src = at.key;
        let mut words = key as u32;
        self.enqueue(
            self.kernels[K_KV_PUT],
            1,
            256,
            &mut args![new_k, src, kc, vc, host, pos, words],
        )
    }
}
