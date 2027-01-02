//! Trạng thái `Runtime`: chuỗi, sức khoẻ, vùng dense, buffer SSM/conv, KV attention, bảng expert.

use super::*;

/// Như `Runtime::pinned_vec`, 0 khi model không có vector này.
pub(super) fn norm_vec(rt: &mut Runtime, bytes: &[u8]) -> Result<u64, GpuError> {
    if bytes.is_empty() {
        return Ok(0);
    }
    rt.pinned_vec(bytes)
}

impl Runtime {
    /// `LLMK_GPU_PIN_RAM`: ghim RAM chứa expert đã preload, để card đọc thẳng qua DMA thay vì
    /// CPU chép sang buffer ghim trung gian. Chế độ LRU không có expert preload nên không ghim.
    /// - `<GiB>`: ghim tối đa chừng đó; `0` tắt.
    /// - `auto` (mặc định): ghim tối đa nửa RAM vật lý, và chỉ khi RAM trống lúc nạp xong còn ít
    ///   nhất `PIN_AUTO_MIN_FREE`. Phần không ghim Windows vẫn đẩy ra đĩa được khi ứng dụng khác cần.
    ///
    /// Gọi sau mỗi lớp nạp xong với `left` là số byte expert còn phải nạp, lần cuối với 0. Ghim
    /// sớm khi RAM trống trừ `left` đủ mức; lần cuối xét lại bằng RAM trống thật, thiếu thì huỷ hết. `least`
    /// thay cho `PIN_AUTO_MIN_FREE` khi bỏ ghim được lúc máy thiếu RAM.
    pub(in crate::gpu) fn pin_ram(
        &mut self,
        session: &Session,
        left: u64,
        least: u64,
    ) -> Result<(), GpuError> {
        let fixed = llmk_env::GPU_PIN_RAM.parse::<u64>();
        if fixed == Some(0) {
            return Ok(());
        }
        let last = left == 0;
        let blobs = session.preloaded_experts();
        if blobs.is_empty() {
            if last && fixed.is_some() {
                llmk_env::say!(
                    "llmk: LLMK_GPU_PIN_RAM bỏ qua, expert không preload vào RAM",
                    "llmk: LLMK_GPU_PIN_RAM ignored, experts are not preloaded into RAM"
                );
            }
            return Ok(());
        }
        let limit = match fixed {
            Some(gib) => gib.saturating_mul(1 << 30),
            None => {
                let Ok(mem) = llmk_core::memory_status() else {
                    return Ok(());
                };
                if mem.available_bytes.saturating_sub(left) < least {
                    if last {
                        self.dev.unpin_hosts()?;
                        llmk_env::say!(
                            "llmk: không ghim RAM: chỉ còn {:.1} GiB trống",
                            "llmk: not pinning RAM: only {:.1} GiB free",
                            mem.available_bytes as f64 / (1u64 << 30) as f64
                        );
                    }
                    return Ok(());
                }
                mem.total_bytes / PIN_AUTO_SHARE
            }
        };
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        // SAFETY: cache preload đủ slot cho mọi expert nên không slot nào bị thu hồi hay cấp
        // lại (`Session::preloaded_experts`); decoder huỷ runtime GPU trước `Session`, và
        // `Device::drop` huỷ đăng ký sau khi stream chép đã xong.
        unsafe { self.dev.pin_hosts(&blobs, limit, last)? };
        if last {
            let (count, bytes) = self.dev.pinned_hosts();
            llmk_env::say!(
                "llmk: ghim {count}/{} expert trong RAM ({:.2} GiB)",
                "llmk: pinned {count}/{} experts in RAM ({:.2} GiB)",
                blobs.len(),
                bytes as f64 / (1u64 << 30) as f64
            );
            let _ = std::io::stderr().flush();
        }
        Ok(())
    }
}

impl Runtime {
    pub(super) fn recurrent(&self) -> [(u64, usize); 2] {
        [(self.ssm, self.ssm_bytes), (self.conv, self.conv_bytes)]
    }

    /// D3: phân loại phần llmk đang giữ trên card. `other` là vùng tạm của prefill và mọi
    /// thứ chưa thuộc nhóm nào, nên ở trạng thái nghỉ nó phải về 0.
    pub(super) fn mem_stats(&mut self) -> Result<super::super::GpuMemory, GpuError> {
        let (free, total) = self.dev.mem_info()?;
        let size = |ptr: u64| self.dev.mem.size_of(ptr) as u64;
        let weights = self.resident.values().map(|m| size(m.ptr)).sum::<u64>()
            + self.vecs.values().map(|&p| size(p)).sum::<u64>()
            + size(self.etab)
            + self.sketch.map_or(0, |sketch| size(sketch.bits))
            + self.guest_held();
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
        let recurrent = size(self.ssm)
            + size(self.conv)
            + self
                .ckpt
                .iter()
                .flatten()
                .map(|&ptr| size(ptr))
                .sum::<u64>();
        let held = self.dev.attn_kv.iter().filter(|kv| kv.1 > 0);
        let kv_row = held.map(|&(ptr, cap, _)| size(ptr) / cap as u64).sum();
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
            kv_cap: self.dev.attn_kv.iter().map(|kv| kv.1).max().unwrap_or(0),
            kv_row,
        })
    }

    /// R8i: sau lỗi đồng bộ khi chép expert hoặc dọn vùng tạm, mọi lượt tính mới đều bị từ chối.
    /// Giải phóng, thống kê và hủy runtime vẫn đi được.
    pub(super) fn ensure_healthy(&self) -> Result<(), GpuError> {
        if self.broken {
            return Err(GpuError::msg(llmk_env::tr!(
                "GPU runtime hỏng sau lỗi đồng bộ, cần mở lại decoder",
                "GPU runtime is broken after a sync error, the decoder needs to be reopened"
            )));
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
        // Chuỗi mới bắt đầu ngắn: trả chỗ của chuỗi dài trước đó.
        self.dev.long_free();
        prefill_room(self);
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
            return Err(GpuError::msg(llmk_env::tr!(
                "expert còn được giữ khi reset",
                "expert is still held at reset"
            )));
        }
        self.dev.try_free_ptr(self.etab)?;
        self.etab = 0;
        self.etab_pending.clear();
        self.etab_late.clear();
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
                    // Model FFN thường: trả một phần của lớp khác còn hơn thu nhỏ cửa sổ.
                    Err(e)
                        if e.code == CUDA_OOM
                            && self.layers.home != [0; 2]
                            && self.evict_lot()? => {}
                    Err(e) if e.code == CUDA_OOM && plan.window > 64 => {
                        plan.window = (plan.window / 2).next_multiple_of(64);
                    }
                    Err(e) if e.code == CUDA_OOM => {
                        plan.on = false;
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
        if j.long {
            return self.dev.attention_dense(plan, j, &mats, qn, kn).map(Some);
        }
        let need = j.keys.len() / 512 + j.selected.len();
        // Cùng nấc với lúc viết (`kv_ahead`): K/V cấp ở đây không phải nới lại sau vài trăm token.
        let home = self.layers.kv_slots(j.slots);
        super::attn_full::kv_step_fit(self, home, need, 512)?;
        // Như decode: thiếu VRAM thì đẩy expert LRU. Về đường từng token chậm hơn nhiều lần.
        loop {
            match self.dev.attn_kv_reserve(j.slot, need, 512, false) {
                Ok(()) => break,
                Err(e) if e.code == CUDA_OOM => {
                    if !self.evict_vram()? {
                        return Ok(None);
                    }
                    self.full = true;
                    self.shrunk = true;
                }
                Err(e) => return Err(e),
            }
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
            return Err(GpuError::msg(llmk_env::tr!(
                "slot conv lệch",
                "conv slot mismatch"
            )));
        }
        let bytes = slots
            .saturating_mul(frames)
            .saturating_mul(channels)
            .saturating_mul(4);
        if self.conv == 0 {
            self.conv = self.dev.alloc_zero(bytes)?;
            self.conv_bytes = bytes;
        } else if self.conv_bytes != bytes {
            return Err(GpuError::msg(llmk_env::tr!(
                "conv state đổi kích thước",
                "conv state changed size"
            )));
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
        let q_norm = norm_vec(self, job.q_norm)?;
        let k_norm = norm_vec(self, job.k_norm)?;
        let kv_dim = job.n_kv * job.head;
        let need = job.k_cache.len() / kv_dim.max(1) + 1;
        if let Some(put) = job.put {
            self.dev.long_enter(job.slot, put)?;
        }
        // KV cache cần chỗ: thiếu VRAM thì đẩy expert LRU ra tới khi đủ.
        while job.put.is_none() {
            // `attn_full.ptx` giữ K/V dạng FP16.
            let (row, keep) = match job.full {
                Some(_) => (kv_dim / 2, true),
                None => (kv_dim, job.direct),
            };
            let home = self.layers.kv_slots(job.slots);
            super::attn_full::kv_step_fit(self, home, need, row)?;
            match self.dev.attn_kv_reserve(job.slot, need, row, keep) {
                Ok(()) => break,
                Err(err) if err.code == CUDA_OOM => {
                    if !self.evict_vram()? {
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        if job.put.is_none() {
            let (k, v) = (job.k_cache, job.v_cache);
            match job.full {
                Some(_) => self.dev.half_kv_sync(job.slot, k, v, kv_dim)?,
                None => self.dev.attn_kv_sync(job.slot, k, v, kv_dim)?,
            }
        }
        let y = self.dev.attn_step(&mut super::super::drv::AttnLaunch {
            mats: [mats[0], mats[1], mats[2], mats[3]],
            out,
            x_dev: job.x_dev,
            q_norm,
            k_norm,
            full: job.full,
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
            flow: job.flow,
        });
        if job.put.is_some() {
            self.dev.long_leave(job.slot);
        }
        y.map(Some)
    }

    /// L16: ghi nhận ô bảng expert đổi (chèn: con trỏ 3 phần; đuổi: 0).
    pub(super) fn etab_note(&mut self, key: ExpertKey, slot: Option<(u64, [Part; 3])>) {
        let (layer, expert) = (key.layer as usize, key.expert as usize);
        if self.etab == 0 || layer >= ETAB_LAYERS || expert >= ETAB_EXPERTS {
            return;
        }
        let entry = etab_entry(slot);
        let cell = layer * ETAB_EXPERTS + expert;
        if slot.is_some() && self.dev.relay_on() {
            self.etab_late.push((cell, entry));
            return;
        }
        // Expert vừa chép đã bị đẩy: bỏ lần ghi còn hoãn, nếu không nó sẽ đè lên lần xoá này.
        self.etab_late.retain(|&(late, _)| late != cell);
        self.etab_pending.push((cell, entry));
    }

    /// Mỗi ô của bảng trên card phải trỏ đúng expert host đang giữ ở đó, hoặc 0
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
        for &(cell, entry) in self.etab_pending.iter().chain(&self.etab_late) {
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
                    llmk_env::tr!("chờ ghi", "pending write")
                } else {
                    "card"
                };
                return Err(llmk_env::text!(
                    "bảng expert lệch ở lớp {} expert {}: {src} {card:x?}, host {host:x?}",
                    "expert table mismatch at layer {} expert {}: {src} {card:x?}, host {host:x?}",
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
        self.etab_late.clear();
        Ok(())
    }

    /// Con trỏ device của vector `bytes`; chép lên ở lần đầu thấy con trỏ host này.
    pub(super) fn pinned_vec(&mut self, bytes: &[u8]) -> Result<u64, GpuError> {
        let key = HostKey::of(bytes);
        if let Some(&ptr) = self.vecs.get(&key) {
            return Ok(ptr);
        }
        // Con trỏ expert chưa nằm trong lệnh nào ở đây: caller tra expert sau khi có vector.
        let ptr = loop {
            match self.dev.alloc(bytes.len()) {
                Ok(ptr) => break ptr,
                Err(err) if err.code == CUDA_OOM => {
                    if !self.evict_vram()? {
                        return Err(err);
                    }
                    self.full = true;
                    self.shrunk = true;
                }
                Err(err) => return Err(err),
            }
        };
        if let Err(err) = self.dev.upload_vector(ptr, bytes) {
            self.dev.free_ptr(ptr);
            return Err(err);
        }
        self.vecs.insert(key, ptr);
        Ok(ptr)
    }

    pub(super) fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }
}
