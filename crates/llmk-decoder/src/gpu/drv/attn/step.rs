//! Các bước của một lần `attn_step`: chiếu q/k/v, ghi K/V, chọn vị trí, lõi split-K, chiếu ra.

use super::super::attn_full::{FullCore, FullPrep, full_part_len, full_splits};
use super::*;
use crate::gpu::ATTN_MAX_POS;

/// Chỗ của từng đầu ra trong scratch (tính theo f32) và cách chia lõi.
struct Tmp {
    kv_dim: usize,
    qg: usize,
    k: usize,
    v: usize,
    idx: usize,
    qn: usize,
    att: usize,
    tab: usize,
    part: usize,
    sel: usize,
    gk: usize,
    gv: usize,
    total: usize,
    /// Độ dài q indexer thô đọc về cùng khoá, 0 khi host không chọn vị trí giữa bước.
    query: usize,
    /// Bước 3B: có `sel` thì lõi chạy trên bản K/V gom gọn `n_att` hàng.
    n_att: usize,
    /// Không cổng, nhìn cả prefix: `attn_full.ptx` với chừng này khối.
    full: Option<usize>,
    /// L12: split-K khi đủ vị trí; mỗi (head, phần) ghi (max, sum, pad, pad, acc[256]).
    splits: usize,
}

impl Tmp {
    fn new(j: &AttnLaunch<'_>, n_pos: usize) -> Self {
        let r4 = |n: usize| n.next_multiple_of(4);
        let kv_dim = j.n_kv * j.head;
        let query = if j.index.is_some() { 512 } else { 0 };
        let qg = 0;
        let k = r4(j.mats[0].rows);
        let v = k + r4(kv_dim);
        let idx = v + r4(kv_dim);
        let qn = idx + r4(j.mats[3].rows) + query;
        let att = qn + j.n_q * j.head;
        let tab = att + j.n_q * j.head;
        let n_att = if j.sel.is_empty() { n_pos } else { j.sel.len() };
        let splits = n_att
            .div_ceil(ATTN_SPLIT_POS)
            .clamp(1, ATTN_SPLIT_MAX)
            .max(n_att.div_ceil(ATTN_MAX_POS));
        let part = tab + r4(j.table.len().max(4));
        let reserved = if j.direct { ATTN_SPLIT_MAX } else { splits };
        let full = j.full.map(|_| full_splits(1, n_pos));
        let parts = match j.full.zip(full) {
            Some((shape, splits)) => full_part_len(shape, 1, splits),
            None => j.n_q * reserved * 260,
        };
        let sel = part + parts;
        let gk = sel + r4(j.sel.len());
        let gv = gk + j.sel.len() * kv_dim;
        let total = if j.direct {
            sel + 4 + ATTN_SPLIT_MAX * ATTN_MAX_POS
        } else {
            gv + j.sel.len() * kv_dim
        };
        Self {
            kv_dim,
            qg,
            k,
            v,
            idx,
            qn,
            att,
            tab,
            part,
            sel,
            gk,
            gv,
            total,
            query,
            n_att,
            full,
            splits,
        }
    }

    /// Số byte khoá và q indexer đọc về host.
    fn index_bytes(&self, j: &AttnLaunch<'_>) -> usize {
        (j.mats[3].rows + self.query) * 4
    }
}

/// Vùng K/V của lớp trên card, `cap` hàng, đã có `have` hàng.
struct Cache {
    k: u64,
    v: u64,
    cap: usize,
    have: usize,
    row: u64,
}

impl Cache {
    /// `size`: số byte mỗi giá trị, 2 khi lõi đi `attn_full.ptx`.
    fn new((ptr, cap, have): (u64, usize, usize), kv_dim: usize, size: usize) -> Self {
        let row = (kv_dim * size) as u64;
        Self {
            k: ptr,
            v: ptr + cap as u64 * row,
            cap,
            have,
            row,
        }
    }

    /// Hàng K và V của vị trí mới.
    fn new_row(&self) -> (u64, u64) {
        let off = self.have as u64 * self.row;
        (self.k + off, self.v + off)
    }
}

fn fits(dev: &Device, j: &AttnLaunch<'_>, (ptr, cap, have): (u64, usize, usize)) -> bool {
    let pipeline = j.index.is_some();
    let [mq, mk, mv, mi] = j.mats;
    let kv_dim = j.n_kv.saturating_mul(j.head);
    let n_pos = have + 1;
    let most = ATTN_SPLIT_MAX * ATTN_MAX_POS;
    let picks = pipeline || !j.sel.is_empty();
    let full = j.full.is_some();
    (full || j.head == 256)
        && j.n_q != 0
        && j.n_kv != 0
        && j.n_q.is_multiple_of(j.n_kv)
        && ptr != 0
        && n_pos <= cap
        && (full || picks || n_pos <= most)
        && (!j.direct || (j.n_q == 16 && j.n_kv == 2 && picks))
        && (!pipeline || (j.direct && mi.rows == 128 && j.sel.is_empty()))
        && j.sel.len() <= most
        && j.sel.iter().all(|&p| (p as usize) < n_pos)
        && mq.rows == j.n_q * j.head * if full { 1 } else { 2 }
        && mk.rows == kv_dim
        && mv.rows == kv_dim
        && j.out.cols == j.n_q * j.head
        && j.kv_new.len() == 2 * kv_dim + mi.rows
        && j.table.len() <= j.head
        && j.table.len().is_multiple_of(2)
        && j.inject.len() == dev.hc_shape.2
        && dev.hcb != 0
}

/// `meta`: dữ liệu chép lên card, phải sống tới khi stream đọc xong; caller giữ kể cả khi lỗi.
pub(super) fn run(
    dev: &mut Device,
    j: &mut AttnLaunch<'_>,
    meta: &mut Vec<f32>,
) -> Result<u64, GpuError> {
    let Some(&entry) = dev.attn_kv.get(j.slot) else {
        return Err(GpuError::msg(llmk_env::tr!(
            "KV attention chưa cấp",
            "attention KV not allocated"
        )));
    };
    if !fits(dev, j, entry) {
        return Err(GpuError::msg(llmk_env::tr!(
            "attention trên card lệch kích thước",
            "on-card attention size mismatch"
        )));
    }
    dev.bind()?;
    let t = Tmp::new(j, entry.2 + 1);
    let kv = Cache::new(entry, t.kv_dim, if j.full.is_some() { 2 } else { 4 });
    dev.grow_scratch(t.total.saturating_mul(4))?;
    dev.grow_y(j.out.rows.saturating_mul(4))?;
    let table = rope_table(dev, j, &t)?;
    if !j.sel.is_empty() && !j.direct {
        meta.extend(j.sel.iter().map(|&p| f32::from_bits(p)));
        dev.htod_bytes(dev.at(t.sel), f32_bytes(meta))?;
    }
    dev.ensure_readback(2 * t.kv_dim * 4 + t.index_bytes(j) + j.inject.len() * 4)?;
    project(dev, j, &t)?;
    // Token chạy liền: `span_prep` tự ghi K/V mới sang RAM. Lệnh chép trên cùng stream bắt card chuyển qua lại
    // giữa bộ chép và bộ tính, tốn khoảng 15 µs mỗi lớp.
    let own = j.flow && j.full.is_some();
    let host = match own {
        true => dev.flow_kv(j.slot, 2 * t.kv_dim, true)?,
        false => 0,
    };
    prepare(dev, j, &t, &kv, (table, host as u64))?;
    let host = match own {
        true => host,
        false => read_back(dev, j, &t, &kv)?,
    };
    if j.direct {
        pick(dev, j, &t, &kv, meta)?;
    }
    if !j.flow {
        // SAFETY: event do ensure_readback tạo.
        dev.check(unsafe {
            (dev.api.event_record)(dev.rb_event as *mut c_void, dev.stream as *mut c_void)
        })?;
    }
    if dev.long_on() {
        dev.long_fill(j.slot, kv.k, kv.v)?;
    }
    if j.direct {
        dev.attention_core_rows(
            1,
            dev.at(t.qn),
            kv.k,
            kv.v,
            dev.at(t.part),
            dev.at(t.sel),
            dev.at(t.qg),
            dev.at(t.att),
            dense::AttnRowMode::Base,
        )?;
    } else {
        core(dev, j, &t, &kv)?;
    }
    dev.launch_kind(j.out, dev.at(t.att), dev.y)?;
    dev.attn_kv[j.slot].2 = kv.have + 1;
    if j.flow {
        return Ok(dev.y);
    }
    // SAFETY: event vừa ghi trên stream này.
    dev.event_wait(dev.rb_event)?;
    let n_new = j.kv_new.len();
    if j.full.is_some() {
        // K rồi V dạng FP16, liền nhau ở đầu vùng nhận.
        // SAFETY: event xác nhận đúng `n_new` giá trị u16, phần đệm chưa ghi.
        let half = unsafe { std::slice::from_raw_parts(host as *const u16, n_new) };
        let mut row = Vec::with_capacity(n_new);
        llmk_cpu::widen_half(half, &mut row);
        j.kv_new.copy_from_slice(&row);
    } else {
        // SAFETY: event xác nhận K, V và khoá indexer dạng f32.
        let back = unsafe { std::slice::from_raw_parts(host as *const f32, n_new) };
        j.kv_new.copy_from_slice(back);
    }
    // SAFETY: `read_back` ghi inject sau toàn bộ chỗ chừa cho K/V và indexer.
    let inject = unsafe {
        std::slice::from_raw_parts((host as *const f32).add(n_new + t.query), j.inject.len())
    };
    j.inject.copy_from_slice(inject);
    Ok(dev.y)
}

/// GEMV q, k, v và khoá indexer. Khi host chọn vị trí giữa bước, khoá và q indexer chạy trước rồi
/// ghi event, để CPU chấm điểm trong lúc card chiếu phần còn lại.
fn project(dev: &mut Device, j: &AttnLaunch<'_>, t: &Tmp) -> Result<(), GpuError> {
    let [mq, mk, mv, mi] = j.mats;
    let x = j.x_dev;
    if let Some((qi, _)) = &j.index {
        dev.launch_kind(mi, x, dev.at(t.idx))?;
        dev.launch_kind(*qi, x, dev.at(t.idx + mi.rows))?;
        let stream = dev.stream as *mut c_void;
        let to = (dev.rb_host + 2 * t.kv_dim * 4) as *mut c_void;
        // SAFETY: vùng K/Q liền nhau, không giao vùng KV và inject ở `read_back`.
        dev.check(unsafe { (dev.api.dtoh_async)(to, dev.at(t.idx), t.index_bytes(j), stream) })?;
        // SAFETY: rb_event thuộc context này, ghi trước các projection chính.
        dev.check(unsafe { (dev.api.event_record)(dev.rb_event as *mut c_void, stream) })?;
    }
    let outs = [(mq, dev.at(t.qg)), (mk, dev.at(t.k)), (mv, dev.at(t.v))];
    dev.launch_joined(&outs, x)?;
    if j.index.is_none() && mi.rows > 0 {
        dev.launch_kind(mi, x, dev.at(t.idx))?;
    }
    Ok(())
}

/// Bảng `(sin, cos)` trên card. Mọi lớp của một token chạy liền dùng cùng bảng, nên chỉ chép ở lớp đầu.
fn rope_table(dev: &mut Device, j: &AttnLaunch<'_>, t: &Tmp) -> Result<u64, GpuError> {
    if j.table.is_empty() {
        return Ok(dev.at(t.tab));
    }
    let bytes = f32_bytes(j.table);
    if !j.flow || j.full.is_none() {
        dev.htod_bytes(dev.at(t.tab), bytes)?;
        return Ok(dev.at(t.tab));
    }
    if dev.rope.1 != bytes {
        if dev.rope.1.len() != bytes.len() {
            dev.stream_sync()?;
            let old = std::mem::take(&mut dev.rope).0;
            dev.free_ptr(old);
            dev.rope.0 = dev.alloc(bytes.len())?;
        }
        dev.htod_bytes(dev.rope.0, bytes)?;
        dev.rope.1 = bytes.to_vec();
    }
    Ok(dev.rope.0)
}

/// Norm và RoPE cho q, k; ghi K/V của vị trí mới vào cache. `table`: bảng RoPE; `host`: xem `FullPrep::host`.
fn prepare(
    dev: &mut Device,
    j: &AttnLaunch<'_>,
    t: &Tmp,
    kv: &Cache,
    (table, host): (u64, u64),
) -> Result<(), GpuError> {
    if let Some(shape) = j.full {
        let (keys, values) = kv.new_row();
        return dev.full_prep(&FullPrep {
            shape,
            raw: [dev.at(t.qg), dev.at(t.k), dev.at(t.v)],
            norms: [j.q_norm, j.k_norm],
            table,
            q: dev.at(t.qn),
            new: [keys, values],
            tokens: 1,
            eps: j.eps,
            host,
        });
    }
    let mut pqg = dev.at(t.qg);
    let mut pk = dev.at(t.k);
    let mut pv = dev.at(t.v);
    let mut pqw = j.q_norm;
    let mut pkw = j.k_norm;
    let mut ptab = table;
    let mut phalf = (j.table.len() / 2) as u32;
    let mut pqo = dev.at(t.qn);
    let (mut pko, mut pvo) = kv.new_row();
    let mut peps = j.eps;
    let mut pnq = j.n_q as u32;
    let grid = (j.n_q + j.n_kv) as u32;
    let mut args = args![pqg, pk, pv, pqw, pkw, ptab, phalf, pqo, pko, pvo, peps, pnq];
    dev.enqueue(dev.kernels[K_ATTN_PREP], grid, 256, &mut args)
}

/// Xếp lệnh đọc K/V mới, khoá indexer và inject về host. Trả địa chỉ đầu vùng nhận.
fn read_back(dev: &mut Device, j: &AttnLaunch<'_>, t: &Tmp, kv: &Cache) -> Result<usize, GpuError> {
    let pipeline = j.index.is_some();
    let kv_bytes = t.kv_dim * 4;
    let row = kv.row as usize;
    let idx = j.mats[3].rows;
    let inj_host = dev.rb_host + 2 * kv_bytes + t.index_bytes(j);
    let host = if j.flow {
        dev.flow_kv(
            j.slot,
            2 * t.kv_dim + if pipeline { 0 } else { idx },
            j.full.is_some(),
        )?
    } else {
        dev.rb_host
    };
    let (k, v) = kv.new_row();
    let inject = dev.hcb + (dev.hc_shape.1.saturating_mul(4) as u64);
    let copies = [
        (host, k, row),
        (host + row, v, row),
        // Khi host chọn vị trí thì `project` đã đọc khoá.
        (
            host + 2 * kv_bytes,
            dev.at(t.idx),
            if pipeline { 0 } else { idx * 4 },
        ),
        (
            inj_host,
            inject,
            if j.flow { 0 } else { j.inject.len() * 4 },
        ),
    ];
    let stream = dev.stream as *mut c_void;
    for (dst, src, bytes) in copies.into_iter().filter(|c| c.2 != 0) {
        // SAFETY: rb_host ghim, đủ chỗ; nguồn là bộ nhớ device của context; cùng stream.
        dev.check(unsafe { (dev.api.dtoh_async)(dst as *mut c_void, src, bytes, stream) })?;
    }
    Ok(host)
}

/// Danh sách vị trí cho lõi nhiều hàng: host chọn theo q/khoá indexer vừa đọc, hoặc `sel` có sẵn.
fn pick(
    dev: &mut Device,
    j: &mut AttnLaunch<'_>,
    t: &Tmp,
    kv: &Cache,
    meta: &mut Vec<f32>,
) -> Result<(), GpuError> {
    let floats = t.index_bytes(j) / 4;
    let keys = j.mats[3].rows;
    let selected = if let Some((_, choose)) = &mut j.index {
        // SAFETY: sau event đầu, chỉ vùng KV và inject có thể còn đang ghi.
        dev.event_wait(dev.rb_event)?;
        let from = (dev.rb_host + 2 * t.kv_dim * 4) as *const f32;
        // SAFETY: DtoH K/Q đã xong, vùng này được cấp bởi ensure_readback.
        let buf = unsafe { std::slice::from_raw_parts(from, floats) };
        let (k, q) = buf.split_at(keys);
        choose(q, k).map_err(GpuError::msg)?
    } else {
        j.sel.to_vec()
    };
    if selected.is_empty() {
        return Err(GpuError::msg(llmk_env::tr!(
            "thiếu vị trí attention sparse",
            "missing sparse attention positions"
        )));
    }
    // Chuỗi dài: `selected` là ô trong vùng của lớp, không phải vị trí.
    let last = if dev.long_on() { kv.cap - 1 } else { kv.have };
    dense::attention_metadata(meta, last, &[selected])?;
    dev.htod_bytes(dev.at(t.sel), f32_bytes(meta))
}

/// Lõi attention của một token trên mọi vị trí, hoặc trên các hàng `sel` gom gọn.
fn core(dev: &mut Device, j: &AttnLaunch<'_>, t: &Tmp, kv: &Cache) -> Result<(), GpuError> {
    if let Some((shape, splits)) = j.full.zip(t.full) {
        return dev.full_core(&FullCore {
            shape,
            q: dev.at(t.qn),
            k: kv.k,
            v: kv.v,
            part: dev.at(t.part),
            out: dev.at(t.att),
            base: kv.have,
            tokens: 1,
            splits,
            sinks: if shape.sinks { j.k_norm } else { 0 },
        });
    }
    let mut pkvd = t.kv_dim as u32;
    let (mut pk, mut pv) = (kv.k, kv.v);
    if !j.sel.is_empty() {
        let mut psel = dev.at(t.sel);
        let (mut pdk, mut pdv) = (dev.at(t.gk), dev.at(t.gv));
        let mut args = args![pk, pv, psel, pdk, pdv, pkvd];
        dev.enqueue(
            dev.kernels[K_ATTN_GATHER],
            j.sel.len() as u32,
            256,
            &mut args,
        )?;
        (pk, pv) = (pdk, pdv);
    }
    let heads = j.n_q as u32;
    let mut pq = dev.at(t.qn);
    let mut pg = dev.at(t.qg);
    let mut po = dev.at(t.att);
    let mut pnpos = t.n_att as u32;
    let mut pgroup = (j.n_q / j.n_kv) as u32;
    let mut pscale = 1.0 / (j.head as f32).sqrt();
    if t.splits == 1 {
        let mut args = args![pq, pk, pv, pg, po, pnpos, pkvd, pgroup, pscale];
        return dev.enqueue(dev.kernels[K_ATTN_DEC], heads, 256, &mut args);
    }
    let mut ppart = dev.at(t.part);
    let mut pchunk = t.n_att.div_ceil(t.splits) as u32;
    let mut pns = t.splits as u32;
    let mut args = args![pq, pk, pv, ppart, pnpos, pkvd, pgroup, pscale, pchunk];
    dev.enqueue_2d(dev.kernels[K_ATTN_PART], heads, pns, 256, &mut args)?;
    let mut args = args![ppart, pg, po, pns];
    dev.enqueue(dev.kernels[K_ATTN_MERGE], heads, 256, &mut args)
}
