//! R11: expert nóng của lô prefill chạy theo nhóm tối đa `GROUP_MAX` expert liên tiếp.
//!
//! Mỗi nhóm: một launch giải lượng tử gate/up của mọi expert (`mma_deq_grp`), một launch gom hàng
//! token (`mma_gath_grp`), một launch gate/up + SiLU (`mma_gu_grp`), một launch giải lượng tử down,
//! rồi `mma_dn` cũ cho từng expert theo đúng thứ tự. Ba kernel gộp sinh từ kernel Bước B bằng
//! `gen_moe_group.py`, giữ nguyên phần số học; `mma_dn` cộng `w * y` vào hàng token theo thứ tự
//! expert như đường từng expert (`mma_layer`), nên `out` trùng từng bit.
//!
//! Vùng làm việc là `batch_tmp` (vùng tạm HC/combine của lô): giữa router và combine MoE nó không
//! chứa gì còn cần, và mọi lệnh chạy theo thứ tự trên compute stream. Không cấp thêm VRAM, để số
//! expert vừa card (và vì vậy logits) giữ như R8g.
use std::ffi::c_void;

use super::{
    DEQUANT_BLOCK, DevKind, DevMat, Device, GpuError, K_DEQUANT_GRP, K_MMA_DN, K_MMA_GATH_GRP,
    K_MMA_GU_GRP, no_retry,
};
// Kernel gộp nhận đúng ba bộ con trỏ; `GROUP_ROWS` là cỡ vùng `XH`/`H`.
use super::moe::moe_fast_on;
use super::ops::{CopyOps, MoeFastOps};
use crate::gpu::{GROUP_MAX, GROUP_ROWS};
use llmk_consts::qwen4::gpu::drv::moe_group::{META_BYTES, SHAPE};

/// Vị trí metadata của lớp trong `batch_tmp`: token ở `base`, trọng số ở `base + off_wts`.
pub(crate) use crate::gpu::MoeGroup as GroupSpace;

/// Một expert của nhóm: (gate, up, down) trên card, phần tử đầu trong mảng token/trọng số của lớp
/// và số token.
pub(crate) struct GroupJob {
    pub mats: [DevMat; 3],
    pub at: usize,
    pub m: usize,
}

pub(crate) struct Layout {
    w: usize,
    off_w: usize,
    off_xh: usize,
    off_h: usize,
    need: usize,
}

fn layout(hidden: usize, inter: usize) -> Layout {
    let w = hidden * inter * 2;
    let off_w = META_BYTES;
    let off_xh = off_w + 2 * GROUP_MAX * w;
    let off_h = off_xh + GROUP_ROWS * hidden * 2;
    Layout {
        w,
        off_w,
        off_xh,
        off_h,
        need: off_h + GROUP_ROWS * inter * 2,
    }
}

/// Byte metadata của `rows` cặp (token, trọng số).
fn meta_bytes(rows: usize) -> (usize, usize) {
    let off_wts = (rows * 4).next_multiple_of(256);
    (off_wts, off_wts + rows * 4)
}

/// R11: GEMM FP16 cho nhóm expert nóng.
pub(crate) trait MoeGroupOps {
    /// R11: chép token và trọng số router của mọi expert nóng trong lớp vào đầu `batch_tmp`, một
    /// lần. `None` (chưa chép gì) khi cỡ model khác, `batch_tmp` chưa có hoặc nhỏ hơn vùng nhóm,
    /// hay metadata quá 1 MiB: caller dùng đường từng expert.
    fn moe_group_begin(
        &mut self,
        ids: &[u32],
        wts: &[f32],
        tokens: usize,
        hidden: usize,
        inter: usize,
    ) -> Result<Option<GroupSpace>, GpuError>;

    /// R11: xếp một nhóm 1..=3 expert nóng, không đợi. `x` f32 `[n, hidden]` của lô, `out` nhận
    /// `w * y` cộng dồn theo thứ tự `jobs`. Mọi lỗi (đã có thể xếp lệnh) không được thử lại.
    fn moe_group_run(
        &mut self,
        space: GroupSpace,
        jobs: &[GroupJob],
        x: u64,
        out: u64,
        hidden: usize,
        inter: usize,
    ) -> Result<(), GpuError>;

    fn moe_group_in(
        &self,
        space: GroupSpace,
        jobs: &[GroupJob],
        x: u64,
        out: u64,
        hidden_inter: (usize, usize),
        lay: &Layout,
    ) -> Result<(), GpuError>;

    /// `count` ma trận Q4_K/Q6_K (`srcs[i]`, kiểu theo bit `i` của `kinds`) giải ra f16 tại
    /// `dst + i * stride`, mỗi ma trận `blocks` khối 256 phần tử.
    fn launch_deq_grp(
        &self,
        dst: u64,
        stride: usize,
        srcs: [u64; 6],
        kinds: u32,
        blocks: u32,
        count: usize,
    ) -> Result<(), GpuError>;
}

impl MoeGroupOps for Device {
    fn moe_group_begin(
        &mut self,
        ids: &[u32],
        wts: &[f32],
        tokens: usize,
        hidden: usize,
        inter: usize,
    ) -> Result<Option<GroupSpace>, GpuError> {
        // R11 review A2: chỉ số token phải nằm trong lô, vì kernel dùng nó làm hàng của `x`/`out`.
        if tokens > u32::MAX as usize || ids.iter().any(|&id| id as usize >= tokens) {
            return Err(GpuError::msg("MoE nhóm: chỉ số token ngoài lô"));
        }
        let (off_wts, bytes) = meta_bytes(ids.len());
        if (hidden, inter) != SHAPE
            || ids.is_empty()
            || ids.len() != wts.len()
            || bytes > META_BYTES
            || self.batch_tmp == 0
            || self.batch_tmp_cap < layout(hidden, inter).need
        {
            return Ok(None);
        }
        let mut table = vec![0u8; bytes];
        for (i, id) in ids.iter().enumerate() {
            table[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        for (i, w) in wts.iter().enumerate() {
            let at = off_wts + i * 4;
            table[at..at + 4].copy_from_slice(&w.to_bits().to_le_bytes());
        }
        // `bind` có thể launch combine treo; chép chạy trên compute stream sau HC của lớp, nên
        // không đè trung gian HC còn đang được đọc.
        self.bind().map_err(no_retry)?;
        let base = self.batch_tmp;
        self.htod_bytes(base, &table).map_err(no_retry)?;
        Ok(Some(GroupSpace {
            base,
            off_wts,
            entries: ids.len(),
        }))
    }

    fn moe_group_run(
        &mut self,
        space: GroupSpace,
        jobs: &[GroupJob],
        x: u64,
        out: u64,
        hidden: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        let bad = |msg: &str| GpuError::msg(format!("MoE nhóm: {msg}"));
        let lay = layout(hidden, inter);
        // R11 review A2: mỗi job phải nằm trong metadata đã chép và không quá `GROUP_ROWS` hàng,
        // tính bằng phép cộng có kiểm tra để không tràn trước khi so.
        let mut rows = 0usize;
        for job in jobs {
            let inside = job.m > 0
                && job.m <= GROUP_ROWS
                && job
                    .at
                    .checked_add(job.m)
                    .is_some_and(|end| end <= space.entries);
            rows = match rows.checked_add(job.m.next_multiple_of(16)) {
                Some(sum) if inside => sum,
                _ => return Err(bad("job ngoài metadata")),
            };
        }
        if jobs.is_empty()
            || jobs.len() > GROUP_MAX
            || (hidden, inter) != SHAPE
            || x == 0
            || out == 0
            || rows > GROUP_ROWS
        {
            return Err(bad("lệch kích thước"));
        }
        if space.base != self.batch_tmp || self.batch_tmp_cap < lay.need {
            return Err(bad("vùng tạm đổi giữa lớp"));
        }
        for job in jobs {
            let [g, u, d] = job.mats;
            let ok = g.rows == inter
                && g.cols == hidden
                && u.rows == inter
                && u.cols == hidden
                && d.rows == hidden
                && d.cols == inter
                && job.m > 0
                && job
                    .mats
                    .iter()
                    .all(|m| matches!(m.kind, DevKind::Q4 | DevKind::Q6));
            if !ok {
                return Err(bad("expert lệch kích thước hoặc kiểu"));
            }
        }
        self.bind().map_err(no_retry)?;
        self.moe_group_in(space, jobs, x, out, (hidden, inter), &lay)
            .map_err(no_retry)
    }

    fn moe_group_in(
        &self,
        space: GroupSpace,
        jobs: &[GroupJob],
        x: u64,
        out: u64,
        (hidden, inter): (usize, usize),
        lay: &Layout,
    ) -> Result<(), GpuError> {
        // Expert vừa chép lên card: compute đợi copy stream (như `mma_layer`).
        self.wait_copies()?;
        let g = jobs.len();
        let base = space.base;
        let wbase = base + lay.off_w as u64;
        let xh = base + lay.off_xh as u64;
        let hbuf = base + lay.off_h as u64;
        let blocks = (hidden * inter / 256) as u32;
        let kind = |m: &DevMat| u32::from(matches!(m.kind, DevKind::Q6));
        // Hàng đầu (padded) của từng expert trong `XH`/`H`.
        let mut row_at = [0usize; GROUP_MAX];
        let mut acc = 0;
        for (i, job) in jobs.iter().enumerate() {
            row_at[i] = acc;
            acc += job.m.next_multiple_of(16);
        }
        let total = acc;
        let bound = |i: usize, unit: usize| -> u32 {
            if i < g {
                (row_at[i] / unit) as u32
            } else {
                u32::MAX
            }
        };

        // 1. gate/up của mọi expert: ma trận 2j là gate, 2j+1 là up của expert j.
        let mut srcs = [jobs[0].mats[0].ptr; 6];
        let mut kinds = 0u32;
        for (j, job) in jobs.iter().enumerate() {
            srcs[2 * j] = job.mats[0].ptr;
            srcs[2 * j + 1] = job.mats[1].ptr;
            kinds |= kind(&job.mats[0]) << (2 * j);
            kinds |= kind(&job.mats[1]) << (2 * j + 1);
        }
        self.launch_deq_grp(wbase, lay.w, srcs, kinds, blocks, 2 * g)?;

        // 2. gom hàng token của cả nhóm sang f16.
        {
            let mut px = x;
            let mut pidx = base;
            let mut pout = xh;
            let mut phid = hidden as u32;
            let mut pm = [0u32; 3];
            let mut pia = [0u32; 3];
            for (j, job) in jobs.iter().enumerate() {
                pm[j] = job.m as u32;
                pia[j] = job.at as u32;
            }
            let [mut m0, mut m1, mut m2] = pm;
            let [mut ia0, mut ia1, mut ia2] = pia;
            let mut rb1 = bound(1, 1);
            let mut rb2 = bound(2, 1);
            let mut args = [
                std::ptr::addr_of_mut!(px).cast::<c_void>(),
                std::ptr::addr_of_mut!(pidx).cast::<c_void>(),
                std::ptr::addr_of_mut!(pout).cast::<c_void>(),
                std::ptr::addr_of_mut!(phid).cast::<c_void>(),
                std::ptr::addr_of_mut!(m0).cast::<c_void>(),
                std::ptr::addr_of_mut!(m1).cast::<c_void>(),
                std::ptr::addr_of_mut!(m2).cast::<c_void>(),
                std::ptr::addr_of_mut!(ia0).cast::<c_void>(),
                std::ptr::addr_of_mut!(ia1).cast::<c_void>(),
                std::ptr::addr_of_mut!(ia2).cast::<c_void>(),
                std::ptr::addr_of_mut!(rb1).cast::<c_void>(),
                std::ptr::addr_of_mut!(rb2).cast::<c_void>(),
            ];
            self.enqueue(self.kernels[K_MMA_GATH_GRP], total as u32, 256, &mut args)?;
        }

        // 3. gate/up + SiLU, tile 16 hàng thuộc expert theo ranh giới tile.
        {
            let mut pa = xh;
            let mut gu = [0u64; 6];
            for j in 0..GROUP_MAX {
                let jj = j.min(g - 1);
                gu[2 * j] = wbase + (2 * jj * lay.w) as u64;
                gu[2 * j + 1] = wbase + ((2 * jj + 1) * lay.w) as u64;
            }
            if moe_fast_on() {
                let mut m_pads = [0usize; GROUP_MAX];
                let mut t64_tiles = 0usize;
                let mut min_mp = usize::MAX;
                for (j, job) in jobs.iter().enumerate() {
                    let mp = job.m.next_multiple_of(16);
                    m_pads[j] = mp;
                    t64_tiles += mp.div_ceil(64);
                    min_mp = min_mp.min(mp);
                }
                let use_t64 = t64_tiles >= 3 && min_mp >= 48;
                self.launch_mma_gu_grp_fast(
                    pa,
                    gu,
                    hbuf,
                    hidden as u32,
                    inter as u32,
                    row_at,
                    m_pads,
                    g,
                    use_t64,
                )?;
            } else {
                let [mut g0, mut u0, mut g1, mut u1, mut g2, mut u2] = gu;
                let mut ph = hbuf;
                let mut pk = hidden as u32;
                let mut pn = inter as u32;
                let mut t1 = bound(1, 16);
                let mut t2 = bound(2, 16);
                let mut args = [
                    std::ptr::addr_of_mut!(pa).cast::<c_void>(),
                    std::ptr::addr_of_mut!(g0).cast::<c_void>(),
                    std::ptr::addr_of_mut!(u0).cast::<c_void>(),
                    std::ptr::addr_of_mut!(g1).cast::<c_void>(),
                    std::ptr::addr_of_mut!(u1).cast::<c_void>(),
                    std::ptr::addr_of_mut!(g2).cast::<c_void>(),
                    std::ptr::addr_of_mut!(u2).cast::<c_void>(),
                    std::ptr::addr_of_mut!(ph).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pk).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pn).cast::<c_void>(),
                    std::ptr::addr_of_mut!(t1).cast::<c_void>(),
                    std::ptr::addr_of_mut!(t2).cast::<c_void>(),
                ];
                self.enqueue_2d(
                    self.kernels[K_MMA_GU_GRP],
                    (inter / 128) as u32,
                    (total / 16) as u32,
                    128,
                    &mut args,
                )?;
            }
        }

        // 4. down của mọi expert, đè lên vùng gate/up (GU đã xếp trước trên cùng stream).
        let mut srcs = [jobs[0].mats[2].ptr; 6];
        let mut kinds = 0u32;
        for (j, job) in jobs.iter().enumerate() {
            srcs[j] = job.mats[2].ptr;
            kinds |= kind(&job.mats[2]) << j;
        }
        self.launch_deq_grp(wbase, lay.w, srcs, kinds, blocks, g)?;

        // 5. `mma_dn` cho từng expert theo thứ tự: cộng `w * y` vào hàng token của `out`.
        for (j, job) in jobs.iter().enumerate() {
            let mp = job.m.next_multiple_of(16);
            let mut ph = hbuf + (row_at[j] * inter * 2) as u64;
            let mut pd = wbase + (j * lay.w) as u64;
            let mut pidx = base + (job.at * 4) as u64;
            let mut pwt = base + (space.off_wts + job.at * 4) as u64;
            let mut pout = out;
            let mut pint = inter as u32;
            let mut phid = hidden as u32;
            let mut pm = job.m as u32;
            if moe_fast_on() {
                self.launch_mma_dn_fast(ph, pd, pidx, pwt, pout, pint, phid, pm, pm > 64)?;
            } else {
                let mut args = [
                    std::ptr::addr_of_mut!(ph).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pd).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pidx).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pwt).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pout).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pint).cast::<c_void>(),
                    std::ptr::addr_of_mut!(phid).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pm).cast::<c_void>(),
                ];
                self.enqueue_2d(
                    self.kernels[K_MMA_DN],
                    (hidden / 256) as u32,
                    (mp / 16) as u32,
                    128,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    fn launch_deq_grp(
        &self,
        dst: u64,
        stride: usize,
        srcs: [u64; 6],
        kinds: u32,
        blocks: u32,
        count: usize,
    ) -> Result<(), GpuError> {
        if moe_fast_on() {
            return self.launch_deq_grp_fast(dst, stride, srcs, kinds, blocks, count);
        }
        let mut pdst = dst;
        let mut pstride = stride as u64;
        let [mut s0, mut s1, mut s2, mut s3, mut s4, mut s5] = srcs;
        let mut pkinds = kinds;
        let mut args = [
            std::ptr::addr_of_mut!(pdst).cast::<c_void>(),
            std::ptr::addr_of_mut!(pstride).cast::<c_void>(),
            std::ptr::addr_of_mut!(s0).cast::<c_void>(),
            std::ptr::addr_of_mut!(s1).cast::<c_void>(),
            std::ptr::addr_of_mut!(s2).cast::<c_void>(),
            std::ptr::addr_of_mut!(s3).cast::<c_void>(),
            std::ptr::addr_of_mut!(s4).cast::<c_void>(),
            std::ptr::addr_of_mut!(s5).cast::<c_void>(),
            std::ptr::addr_of_mut!(pkinds).cast::<c_void>(),
        ];
        self.enqueue_2d(
            self.kernels[K_DEQUANT_GRP],
            blocks,
            count as u32,
            DEQUANT_BLOCK,
            &mut args,
        )
    }
}
