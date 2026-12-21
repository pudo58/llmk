//! Trạng thái `Runtime`: chuỗi, sức khoẻ, vùng dense, buffer SSM/conv, KV attention, bảng expert.

use super::*;

impl Runtime {
    /// `LLMK_GPU_PIN_RAM`: ghim RAM chứa expert đã preload, để card đọc thẳng qua DMA thay vì
    /// CPU chép sang buffer ghim trung gian. Chế độ LRU không có expert preload nên không ghim.
    /// - `<GiB>`: ghim tối đa chừng đó; `0` tắt.
    /// - `auto` (mặc định): ghim tối đa nửa RAM vật lý, và chỉ khi RAM trống lúc này còn ít nhất
    ///   `PIN_AUTO_MIN_FREE`. Phần không ghim Windows vẫn đẩy ra đĩa được khi ứng dụng khác cần.
    pub(super) fn pin_ram(&mut self, session: &Session) -> Result<(), GpuError> {
        let fixed = llmk_env::GPU_PIN_RAM.parse::<u64>();
        if fixed == Some(0) {
            return Ok(());
        }
        let blobs = session.preloaded_experts();
        if blobs.is_empty() {
            if fixed.is_some() {
                eprintln!("llmk: LLMK_GPU_PIN_RAM bỏ qua, expert không preload vào RAM");
            }
            return Ok(());
        }
        let limit = match fixed {
            Some(gib) => gib.saturating_mul(1 << 30),
            None => {
                let Ok(mem) = llmk_core::memory_status() else {
                    return Ok(());
                };
                if mem.available_bytes < PIN_AUTO_MIN_FREE {
                    eprintln!(
                        "llmk: không ghim RAM: chỉ còn {:.1} GiB trống",
                        mem.available_bytes as f64 / (1u64 << 30) as f64
                    );
                    return Ok(());
                }
                mem.total_bytes / PIN_AUTO_SHARE
            }
        };
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        let tick = std::time::Instant::now();
        // SAFETY: cache preload đủ slot cho mọi expert nên không slot nào bị thu hồi hay cấp
        // lại (`Session::preloaded_experts`); decoder huỷ runtime GPU trước `Session`, và
        // `Device::drop` huỷ đăng ký sau khi stream chép đã xong.
        let (count, bytes) = unsafe { self.dev.pin_hosts(&blobs, limit)? };
        eprintln!(
            "llmk: ghim {count}/{} expert trong RAM ({:.2} GiB) mất {:.0} ms",
            blobs.len(),
            bytes as f64 / (1u64 << 30) as f64,
            tick.elapsed().as_secs_f64() * 1e3
        );
        let _ = std::io::stderr().flush();
        Ok(())
    }
}

impl Runtime {
    pub(super) fn recurrent(&self) -> [(u64, usize); 2] {
        [(self.ssm, self.ssm_bytes), (self.conv, self.conv_bytes)]
    }

    pub(super) fn seq_save(&mut self) -> Result<Option<Vec<usize>>, GpuError> {
        if self.gdn_cpu || self.ssm == 0 {
            return Ok(None);
        }
        for (i, (src, bytes)) in self.recurrent().into_iter().enumerate() {
            if src == 0 || bytes == 0 {
                continue;
            }
            if self.ckpt[i] == 0 {
                self.ckpt[i] = match self.dev.alloc(bytes) {
                    Ok(ptr) => ptr,
                    Err(err) if err.code == CUDA_OOM => return Ok(None),
                    Err(err) => return Err(err),
                };
            }
            // Cùng stream với kernel DeltaNet: bản lưu thấy đúng trạng thái sau token trước.
            self.dev.dtod(self.ckpt[i], src, bytes)?;
        }
        Ok(Some(self.dev.attn_kv_lens()))
    }

    pub(super) fn seq_restore(&mut self, kv: &[usize]) -> Result<(), GpuError> {
        for (i, (dst, bytes)) in self.recurrent().into_iter().enumerate() {
            if dst != 0 && bytes != 0 {
                if self.ckpt[i] == 0 {
                    return Err(GpuError::msg("chưa có bản lưu trạng thái chuỗi"));
                }
                self.dev.dtod(dst, self.ckpt[i], bytes)?;
            }
        }
        self.dev.attn_kv_truncate(kv);
        Ok(())
    }

    /// D3: phân loại phần llmk đang giữ trên card. `other` là vùng tạm của prefill và mọi
    /// thứ chưa thuộc nhóm nào, nên ở trạng thái nghỉ nó phải về 0.
    pub(super) fn mem_stats(&mut self) -> Result<super::super::GpuMemory, GpuError> {
        let (free, total) = self.dev.mem_info()?;
        let size = |ptr: u64| self.dev.mem.size_of(ptr) as u64;
        let weights = self.resident.values().map(|m| size(m.ptr)).sum::<u64>()
            + self.vecs.values().map(|&p| size(p)).sum::<u64>()
            + size(self.etab);
        // R8: Ledger chỉ biết địa chỉ gốc của từng lần cấp: đếm khối arena và slot cấp riêng.
        let own: Vec<u64> = self
            .experts
            .values()
            .filter(|s| s.backing == Backing::Own)
            .map(|s| s.ptr)
            .collect();
        let bases: Vec<u64> = self.arena.iter().flat_map(Arena::bases).collect();
        let experts = own.iter().chain(&bases).map(|&p| size(p)).sum::<u64>();
        let expert_allocs = (own.len() + bases.len()) as u64;
        let expert_capacity = own.len() + self.arena.as_ref().map_or(0, Arena::capacity);
        let expert_unused = self
            .arena
            .as_ref()
            .map_or(0, |a| (a.free() * a.stride) as u64);
        let recurrent = size(self.ssm) + size(self.conv) + size(self.ckpt[0]) + size(self.ckpt[1]);
        let d = self.dev.mem_snapshot();
        let sequence = d.sequence as u64 + recurrent;
        let known = weights + experts + sequence + d.scratch as u64;
        Ok(super::super::GpuMemory {
            free,
            total,
            live: d.live as u64,
            peak: d.peak as u64,
            allocs: d.allocs,
            frees: d.frees,
            weights,
            experts,
            sequence,
            scratch: d.scratch as u64,
            other: (d.live as u64).saturating_sub(known),
            pinned_host: d.pinned_host as u64,
            slots: self.experts.len(),
            cap: self.cap,
            graphs: d.graphs,
            expert_allocs,
            expert_capacity,
            expert_unused,
        })
    }

    /// R8i: sau lỗi đồng bộ khi chép expert hoặc dọn vùng tạm, mọi lượt tính mới đều bị từ chối.
    /// Giải phóng, thống kê và hủy runtime vẫn đi được.
    pub(super) fn ensure_healthy(&self) -> Result<(), GpuError> {
        if self.broken {
            return Err(GpuError::msg(
                "GPU runtime hỏng sau lỗi đồng bộ, cần mở lại decoder",
            ));
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self, keep_experts: bool) -> Result<(), GpuError> {
        self.ensure_healthy()?;
        if let Err(err) = self.dev.reset_sequence(
            [(self.ssm, self.ssm_bytes), (self.conv, self.conv_bytes)],
            keep_experts,
        ) {
            self.broken = true;
            return Err(err);
        }
        self.gdn_cpu = false;
        // Lượt prefill mới dùng lại sức chứa của prefill.
        if self.prefill_cap != 0 {
            self.cap = std::mem::take(&mut self.prefill_cap);
            if self.experts.len() < self.cap {
                self.full = false;
            }
        }
        if !keep_experts && let Err(err) = self.clear_experts() {
            self.broken = true;
            return Err(err);
        }
        Ok(())
    }

    /// Chỉ sau reset_sequence (đã đợi cả hai stream). Bỏ ETAB trước khi
    /// trả slot để lần route sau dựng bảng mới, không phát lại con trỏ cũ.
    pub(super) fn clear_experts(&mut self) -> Result<(), GpuError> {
        if self.experts.values().any(|slot| slot.users != 0) {
            return Err(GpuError::msg("expert còn được giữ khi reset"));
        }
        self.dev.try_free_ptr(self.etab)?;
        self.etab = 0;
        self.etab_pending.clear();
        for key in self.experts.keys().copied().collect::<Vec<_>>() {
            self.evict_key(key)?;
        }
        while let Some(block) = self.arena.as_ref().and_then(Arena::empty_block) {
            self.free_block(block)?;
        }
        self.full = false;
        self.shrunk = false;
        self.clock = 0;
        Ok(())
    }

    pub(super) fn reserve_dense(
        &mut self,
        plan: &mut super::super::DenseBatch,
    ) -> Result<bool, GpuError> {
        if plan.ptr == 0 {
            loop {
                match self.dev.alloc(Device::dense_bytes(plan)) {
                    Ok(p) => {
                        plan.ptr = p;
                        break;
                    }
                    Err(e) if e.code == CUDA_OOM && plan.window > 64 => {
                        plan.window = (plan.window / 2).next_multiple_of(64);
                    }
                    Err(e) if e.code == CUDA_OOM => {
                        plan.stage = 0;
                        return Ok(false);
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        Ok(true)
    }

    pub(super) fn attention_dense(
        &mut self,
        plan: &mut super::super::DenseBatch,
        j: &mut super::super::DenseAttention<'_>,
    ) -> Result<Option<usize>, GpuError> {
        if !j.fresh {
            // Lần gọi tiếp của cùng lớp: trọng số đã bung, KV đã cấp ở lần đầu. Norm đã nằm
            // trên card từ lần đầu, `pinned_vec` chỉ tra lại.
            let qn = self.pinned_vec(j.norms[0])?;
            let kn = self.pinned_vec(j.norms[1])?;
            return self.dev.attention_dense(plan, j, &[], qn, kn).map(Some);
        }
        let mut mats = Vec::with_capacity(4);
        for (w, (r, c)) in
            j.weights
                .iter()
                .zip([(8192, 2048), (512, 2048), (512, 2048), (2048, 4096)])
        {
            let Some(mat) = self.resident_mat(w, r, c) else {
                return Ok(None);
            };
            // Q8: tensor Q8_0 (`qwen35moe`), `expand_dense` giải ra f16.
            if !matches!(
                mat.kind,
                DevKind::Q4 | DevKind::Q6 | DevKind::F16 | DevKind::Q8
            ) {
                return Ok(None);
            }
            mats.push(mat);
        }
        if !self.reserve_dense(plan)? {
            return Ok(None);
        }
        let qn = self.pinned_vec(j.norms[0])?;
        let kn = self.pinned_vec(j.norms[1])?;
        let need = j.keys.len() / 512 + j.selected.len();
        match self.dev.attn_kv_reserve(j.slot, need, 512, false) {
            Err(e) if e.code == CUDA_OOM => return Ok(None),
            r => r?,
        }
        self.dev.attn_kv_sync(j.slot, j.keys, j.values, 512)?;
        self.dev.attention_dense(plan, j, &mats, qn, kn).map(Some)
    }

    pub(super) fn ensure_ssm(
        &mut self,
        slots: usize,
        n_v: usize,
        d: usize,
    ) -> Result<bool, GpuError> {
        if self.gdn_cpu {
            return Ok(false);
        }
        if self.ssm != 0 {
            return Ok(true);
        }
        let Some(bytes) = n_v
            .checked_mul(d)
            .and_then(|n| n.checked_mul(d))
            .and_then(|n| n.checked_mul(4))
            .and_then(|stride| stride.checked_mul(slots))
        else {
            self.gdn_cpu = true;
            return Ok(false);
        };
        if bytes == 0 {
            self.gdn_cpu = true;
            return Ok(false);
        }
        match self.dev.alloc_zero(bytes) {
            Ok(ptr) => {
                self.ssm = ptr;
                self.ssm_bytes = bytes;
                Ok(true)
            }
            Err(err) => {
                if err.code == CUDA_OOM {
                    self.gdn_cpu = true;
                    Ok(false)
                } else {
                    Err(err)
                }
            }
        }
    }

    pub(super) fn ensure_conv(
        &mut self,
        slots: usize,
        slot: usize,
        k: usize,
        channels: usize,
    ) -> Result<u64, GpuError> {
        let frames = k.saturating_sub(1);
        if frames == 0 || channels == 0 {
            return Ok(0);
        }
        if slot >= slots {
            return Err(GpuError::msg("slot conv lệch"));
        }
        let bytes = slots
            .saturating_mul(frames)
            .saturating_mul(channels)
            .saturating_mul(4);
        if self.conv == 0 {
            self.conv = self.dev.alloc_zero(bytes)?;
            self.conv_bytes = bytes;
        } else if self.conv_bytes != bytes {
            return Err(GpuError::msg("conv state đổi kích thước"));
        }
        let off = slot
            .saturating_mul(frames)
            .saturating_mul(channels)
            .saturating_mul(4);
        Ok(self.conv + off as u64)
    }

    pub(super) fn resident_mat(&self, weight: &[u8], rows: usize, cols: usize) -> Option<DevMat> {
        let mat = self.resident.get(&HostKey::of(weight))?;
        if mat.rows != rows || mat.cols != cols {
            return None;
        }
        Some(DevMat {
            ptr: mat.ptr,
            rows: mat.rows,
            cols: mat.cols,
            kind: mat.kind,
        })
    }

    pub(super) fn attn_dev(&mut self, job: AttnJob<'_>) -> Result<Option<u64>, GpuError> {
        let mut mats = Vec::with_capacity(4);
        for &(weight, rows) in &job.proj {
            // Model không có indexer: khoá indexer trống, `attn_step` bỏ GEMV của nó.
            if weight.is_empty() && rows == 0 {
                mats.push(DevMat {
                    ptr: 0,
                    rows: 0,
                    cols: job.hidden,
                    kind: DevKind::F32,
                });
                continue;
            }
            let Some(mat) = self.resident_mat(weight, rows, job.hidden) else {
                return Ok(None);
            };
            mats.push(mat);
        }
        let Some(out) = self.resident_mat(job.out, job.hidden, job.n_q * job.head) else {
            return Ok(None);
        };
        let index = match job.index {
            Some((weight, pick)) => {
                let Some(qi) = self.resident_mat(weight, 512, job.hidden) else {
                    return Ok(None);
                };
                Some((qi, pick))
            }
            None => None,
        };
        let q_norm = self.pinned_vec(job.q_norm)?;
        let k_norm = self.pinned_vec(job.k_norm)?;
        let kv_dim = job.n_kv * job.head;
        let need = job.k_cache.len() / kv_dim.max(1) + 1;
        // KV cache cần chỗ: thiếu VRAM thì đẩy expert LRU ra tới khi đủ.
        loop {
            match self.dev.attn_kv_reserve(job.slot, need, kv_dim, job.direct) {
                Ok(()) => break,
                Err(err) if err.code == CUDA_OOM => {
                    if !self.evict_vram()? {
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        self.dev
            .attn_kv_sync(job.slot, job.k_cache, job.v_cache, kv_dim)?;
        let y = self.dev.attn_step(&mut super::super::drv::AttnLaunch {
            mats: [mats[0], mats[1], mats[2], mats[3]],
            out,
            x_dev: job.x_dev,
            q_norm,
            k_norm,
            table: job.table,
            slot: job.slot,
            n_q: job.n_q,
            n_kv: job.n_kv,
            head: job.head,
            eps: job.eps,
            kv_new: job.kv_new,
            inject: job.inject,
            sel: job.sel,
            direct: job.direct,
            index,
        })?;
        Ok(Some(y))
    }

    /// L16: ghi nhận ô bảng expert đổi (chèn: con trỏ 3 phần; đuổi: 0).
    pub(super) fn etab_note(&mut self, key: ExpertKey, slot: Option<(u64, [Part; 3])>) {
        let (layer, expert) = (key.layer as usize, key.expert as usize);
        if self.etab == 0 || layer >= ETAB_LAYERS || expert >= ETAB_EXPERTS {
            return;
        }
        let entry = etab_entry(slot);
        self.etab_pending
            .push((layer * ETAB_EXPERTS + expert, entry));
    }

    /// Mục 4 PLAN_V3: mỗi ô của bảng trên card phải trỏ đúng expert host đang giữ ở đó, hoặc 0
    /// khi host không giữ. Ô còn chờ ghi (`etab_pending`, ghi ở lần MoE kế) thì giá trị chờ
    /// cuối cùng phải khớp host, còn giá trị trên card chưa xét. Trả số ô có expert.
    pub(super) fn etab_check(&mut self) -> Result<usize, String> {
        let cells = ETAB_LAYERS * ETAB_EXPERTS;
        let mut want = vec![[0u64; 4]; cells];
        for (key, slot) in &self.experts {
            let (layer, expert) = (key.layer as usize, key.expert as usize);
            if layer < ETAB_LAYERS && expert < ETAB_EXPERTS {
                want[layer * ETAB_EXPERTS + expert] = etab_entry(Some((slot.ptr, slot.parts)));
            }
        }
        let held = want.iter().filter(|e| e[0] != 0).count();
        if self.etab == 0 {
            return Ok(held);
        }
        let mut waiting: HashMap<usize, [u64; 4]> = HashMap::new();
        for &(cell, entry) in &self.etab_pending {
            waiting.insert(cell, entry);
        }
        let mut raw = vec![0f32; cells * 8];
        self.dev.read_f32(self.etab, &mut raw).map_err(|e| e.msg)?;
        let word =
            |i: usize| (raw[2 * i].to_bits() as u64) | ((raw[2 * i + 1].to_bits() as u64) << 32);
        for (cell, host) in want.iter().enumerate() {
            let card = match waiting.get(&cell) {
                Some(entry) => *entry,
                None => std::array::from_fn(|k| word(cell * 4 + k)),
            };
            if card != *host {
                let src = if waiting.contains_key(&cell) {
                    "chờ ghi"
                } else {
                    "card"
                };
                return Err(format!(
                    "bảng expert lệch ở lớp {} expert {}: {src} {card:x?}, host {host:x?}",
                    cell / ETAB_EXPERTS,
                    cell % ETAB_EXPERTS
                ));
            }
        }
        Ok(held)
    }

    /// L16: cấp bảng expert (nếu chưa) và dựng lại từ `experts`.
    pub(super) fn ensure_etab(&mut self) -> Result<(), GpuError> {
        if self.etab != 0 {
            return Ok(());
        }
        let cells = ETAB_LAYERS * ETAB_EXPERTS;
        let mut table = vec![0u64; cells * 4];
        for (key, slot) in &self.experts {
            let (layer, expert) = (key.layer as usize, key.expert as usize);
            if layer < ETAB_LAYERS && expert < ETAB_EXPERTS {
                let at = (layer * ETAB_EXPERTS + expert) * 4;
                table[at..at + 4].copy_from_slice(&etab_entry(Some((slot.ptr, slot.parts))));
            }
        }
        let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        // Copy expert đang treo phải xong trước khi bảng trỏ vào chúng.
        self.dev.sync_copies()?;
        let ptr = self.dev.alloc(bytes.len())?;
        if let Err(err) = self.dev.upload(ptr, &bytes) {
            self.dev.free_ptr(ptr);
            return Err(err);
        }
        self.etab = ptr;
        self.etab_pending.clear();
        Ok(())
    }

    /// Con trỏ device của vector `bytes`; chép lên ở lần đầu thấy con trỏ host này.
    pub(super) fn pinned_vec(&mut self, bytes: &[u8]) -> Result<u64, GpuError> {
        let key = HostKey::of(bytes);
        if let Some(&ptr) = self.vecs.get(&key) {
            return Ok(ptr);
        }
        let ptr = self.dev.alloc(bytes.len())?;
        if let Err(err) = self.dev.upload_vector(ptr, bytes) {
            self.dev.free_ptr(ptr);
            return Err(err);
        }
        self.vecs.insert(key, ptr);
        Ok(ptr)
    }

    pub(super) fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        if self.clock == 0 {
            // R8e: sau quay vòng `last` có thể trùng thứ tự cũ; chọn bằng quét từ đây.
            self.idle.disable();
        }
        self.clock
    }
}
