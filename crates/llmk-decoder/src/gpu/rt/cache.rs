//! Cache expert trong VRAM của `Runtime`: cấp slot, arena, đẩy ra, LRU, bản host.

use super::*;

mod pin;
use pin::upload_mat;

/// Cache expert trên card của `Runtime`: slot, chép, LRU và đẩy expert.
pub(super) trait ExpertCache {
    fn pin(&mut self, session: &Session, mats: &[MatSpec]) -> Result<(), GpuError>;

    fn launch(
        &mut self,
        weight: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<bool, GpuError>;

    fn make_room(&mut self, bytes: usize) -> Result<bool, GpuError>;

    /// Khi cache đã đầy (đủ `cap` expert hoặc VRAM đã hết một lần): gỡ expert LRU không ai
    /// giữ có slot ít nhất `bytes` byte, trả vùng nhớ và sức chứa của nó để dùng lại.
    /// Không giải phóng gì: `cuMemFree` và `cuMemAlloc` mỗi lần miss tốn hàng trăm µs.
    fn reuse_slot(&mut self, bytes: usize) -> Option<(u64, usize, Backing)>;

    /// Đường R7: mỗi expert một `cuMemAlloc`. Dùng khi tắt arena hoặc blob lớn hơn ô arena.
    fn own_slot(&mut self, bytes: usize) -> Result<Option<(u64, usize, Backing)>, GpuError>;

    /// R8: ô arena cho một expert mới. Tập expert và thứ tự đẩy giữ như `own_slot`: chạm `cap`
    /// hoặc VRAM hết thì lấy vùng của expert LRU không ai giữ; còn chỗ thì dùng ô trống, hết ô
    /// thì cấp khối mới. Không bao giờ vượt `cap` slot vật lý.
    fn arena_slot(&mut self, bytes: usize) -> Result<Option<(u64, usize, Backing)>, GpuError>;

    /// Cấp thêm một khối ô cho arena, theo `cap` và phần VRAM trên sàn. `false` khi không cấp được.
    fn grow_arena(&mut self) -> Result<bool, GpuError>;

    /// Số expert card chứa được với phần VRAM đã cấp (ô arena, kể cả ô trống, và ô cấp riêng).
    fn expert_places(&self) -> usize;

    /// Trả bộ nhớ của một slot đã gỡ khỏi `experts`.
    /// Trả chỗ của expert chưa vào sổ (upload lỗi, card đã đợi xong). R11 review C3: cùng chính
    /// sách với `evict_key`, `cuMemFree` lỗi thì cách ly con trỏ, đánh dấu hỏng và trả lỗi.
    fn release_backing(&mut self, ptr: u64, backing: Backing) -> Result<(), GpuError>;

    /// Lấy VRAM cho cấp phát khác (activation, KV, vùng tạm) khi driver báo hết. Không arena:
    /// đẩy một expert LRU như R7. Có arena: chỉ trả được cả khối, nên trả khối rỗng, hoặc
    /// expert cấp riêng LRU, hoặc khối mà mọi expert trong đó đều rảnh và cũ nhất (theo lần dùng
    /// gần nhất của cả khối). `Ok(true)` khi đã thật sự trả bộ nhớ cho driver, `Ok(false)` khi
    /// không còn gì trả được. R8i: lỗi đợi card hoặc `cuMemFree` thành `Err` và đánh dấu runtime
    /// hỏng, không lẫn với "không có nạn nhân" (caller sẽ rơi sang đường lùi và che lỗi thật).
    fn evict_vram(&mut self) -> Result<bool, GpuError>;

    /// R8i: gỡ expert `key` (đã đợi card) và trả vùng nhớ. Ô arena về arena; slot cấp riêng
    /// qua `try_free_ptr`, lỗi thì cách ly con trỏ vào `lost` và đánh dấu runtime hỏng.
    fn evict_key(&mut self, key: ExpertKey) -> Result<(), GpuError>;

    /// Trả khối rỗng `block` cho driver. Lỗi `cuMemFree` thì giữ khối trong sổ (Ledger không
    /// đổi), đánh dấu runtime hỏng và trả lỗi.
    fn free_block(&mut self, block: u32) -> Result<bool, GpuError>;

    /// Expert theo thứ tự lặp của `experts` (thứ tự này quyết định hoà, như R7).
    fn lru_view(&self) -> impl Iterator<Item = (ExpertKey, LruEntry)> + '_;

    /// R8e: nạn nhân của `reuse_slot`, cùng đáp án với `lru_victim` trên sổ. Chỉ mục trả lời
    /// được thì không quét; không thì quét như R8i (`ins_scan_ms` chỉ tính lần quét thật).
    fn pick_victim(&mut self, bytes: usize) -> Option<ExpertKey>;

    /// R8e: giữ expert đã có trên card (trúng). Gọi sau `bind_hosts`; một lần `tick`.
    fn acquire_cached(&mut self, key: ExpertKey);

    /// Cùng kết quả với `lru_victim` trên mọi slot, nhưng một lần quét dùng cho nhiều lần chọn: dấu
    /// LRU chỉ tăng, nên khoá trong hàng còn nguyên dấu là khoá cũ nhất.
    fn queued_victim(&mut self, bytes: usize) -> Option<ExpertKey>;

    /// R8e: thả một lần giữ. Chỉ lần thả đưa `users` từ 1 về 0 thêm expert vào chỉ mục; thả thừa
    /// (đã 0) không thêm lần hai. Không đổi `last`.
    fn release_cached(&mut self, key: ExpertKey);

    /// R8e: đóng dấu LRU mới cho expert có trên card (`touch_experts`, `restamp_experts`).
    /// `false` khi không có, và khi đó không `tick`.
    fn stamp_cached(&mut self, key: ExpertKey) -> bool;

    /// Gỡ `key` khỏi sổ (experts, chỉ mục LRU, ETAB, `by_host`), chưa trả vùng nhớ.
    fn detach_expert(&mut self, key: ExpertKey) -> Option<Slot>;

    fn bind_hosts(&mut self, key: ExpertKey, hosts: [HostKey; 3]);
}

impl ExpertCache for Runtime {
    fn pin(&mut self, session: &Session, mats: &[MatSpec]) -> Result<(), GpuError> {
        let mut max_rows = 0usize;
        let mut max_cols = 0usize;
        let places = places(mats);
        let mut blocks: HashMap<usize, u64> = HashMap::new();
        for (mat, place) in mats.iter().zip(places) {
            let first = session
                .resident_tensor(&mat.name)
                .map_err(|err| GpuError::msg(err.to_string()))?;
            let host = HostKey::of(first);
            // Ma trận gộp: hàng của `then` nối sau, cùng khoá host của tensor đầu.
            let joined;
            let raw: &[u8] = match &mat.then {
                Some(next) => {
                    let next = session
                        .resident_tensor(next)
                        .map_err(|err| GpuError::msg(err.to_string()))?;
                    joined = [first, next].concat();
                    &joined
                }
                None => first,
            };
            max_rows = max_rows.max(mat.rows);
            max_cols = max_cols.max(mat.cols);
            // Kế hoạch chọn dạng theo số byte trong mục lục; byte thật phải khớp.
            if raw.len() as u64 != mat.src_bytes {
                return Err(GpuError::msg(llmk_env::text!(
                    "{}: {} byte, kế hoạch ghim cần {}",
                    "{}: {} bytes, the pin plan needs {}",
                    mat.name,
                    raw.len(),
                    mat.src_bytes
                )));
            }
            let place = match place {
                Some((head, at, bytes)) => {
                    let block = match blocks.get(&head) {
                        Some(&block) => block,
                        None => *blocks
                            .entry(head)
                            .or_insert(self.dev.alloc(bytes as usize)?),
                    };
                    Some(block + at)
                }
                None => None,
            };
            let (kind, ptr) = upload_mat(&mut self.dev, mat, raw, place)?;
            self.resident.insert(
                host,
                Mat {
                    ptr,
                    rows: mat.rows,
                    cols: mat.cols,
                    kind,
                },
            );
        }
        if max_rows > 0 || max_cols > 0 {
            self.dev
                .reserve(max_cols.saturating_mul(4), max_rows.saturating_mul(4))?;
        }
        Ok(())
    }

    fn launch(
        &mut self,
        weight: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<bool, GpuError> {
        let host = HostKey::of(weight);
        let resident = self.resident.get(&host).map(|mat| DevMat {
            ptr: mat.ptr,
            rows: mat.rows,
            cols: mat.cols,
            kind: mat.kind,
        });
        if let Some(mat) = resident {
            if mat.rows != rows || mat.cols != cols {
                return Ok(false);
            }
            let started = std::time::Instant::now();
            self.dev.gemv_kind(mat, x, y)?;
            GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            GEMV_N.fetch_add(1, Relaxed);
            return Ok(true);
        }
        // Chỉ tin địa chỉ khi expert đang được giữ: lúc giữ, `bind_hosts` vừa gắn địa chỉ này.
        // Expert đã thả thì RAM ở đó có thể đã chứa expert khác.
        let expert = self.by_host.get(&host).copied().and_then(|loc| {
            let slot = self.experts.get(&loc.key).filter(|slot| slot.users > 0);
            slot.map(|slot| {
                let part = slot.parts[loc.part];
                DevMat {
                    ptr: slot.ptr.saturating_add(part.offset as u64),
                    rows: part.rows,
                    cols: part.cols,
                    kind: match part.kind {
                        0 => DevKind::Q4,
                        _ => DevKind::Q6,
                    },
                }
            })
        });
        let Some(mat) = expert else {
            return Ok(false);
        };
        if mat.rows != rows || mat.cols != cols {
            return Ok(false);
        }
        let started = std::time::Instant::now();
        self.dev.gemv_kind(mat, x, y)?;
        GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        GEMV_N.fetch_add(1, Relaxed);
        Ok(true)
    }

    fn make_room(&mut self, bytes: usize) -> Result<bool, GpuError> {
        let floor = if self.ssm == 0 && !self.gdn_cpu {
            RESERVE + SSM_BUDGET
        } else {
            RESERVE
        };
        let need = (bytes as u64).saturating_add(floor);
        loop {
            let tick = std::time::Instant::now();
            let free = self.dev.mem_free_near(need)?;
            INS_INFO_US.fetch_add(tick.elapsed().as_micros() as u64, Relaxed);
            let over = self.cap == 0 || self.experts.len() >= self.cap;
            if !over && free >= need {
                return Ok(true);
            }
            self.full = true;
            if !self.evict_vram()? {
                return Ok(false);
            }
        }
    }

    fn reuse_slot(&mut self, bytes: usize) -> Option<(u64, usize, Backing)> {
        if self.cap == 0 || (!self.full && self.experts.len() < self.cap) {
            return None;
        }
        let pick = std::time::Instant::now();
        let key = self.pick_victim(bytes);
        let detach = std::time::Instant::now();
        INS_PICK_NS.fetch_add((detach - pick).as_nanos() as u64, Relaxed);
        let key = key?;
        let slot = self.detach_expert(key)?;
        INS_DETACH_NS.fetch_add(detach.elapsed().as_nanos() as u64, Relaxed);
        EVICT.fetch_add(1, Relaxed);
        Some((slot.ptr, slot.bytes, slot.backing))
    }

    fn own_slot(&mut self, bytes: usize) -> Result<Option<(u64, usize, Backing)>, GpuError> {
        if let Some(reused) = self.reuse_slot(bytes) {
            return Ok(Some(reused));
        }
        for _ in 0..8 {
            if !self.make_room(bytes)? {
                return Ok(None);
            }
            let tick = std::time::Instant::now();
            let got = self.dev.alloc(bytes);
            INS_ALLOC_US.fetch_add(tick.elapsed().as_micros() as u64, Relaxed);
            match got {
                Ok(ptr) => return Ok(Some((ptr, bytes, Backing::Own))),
                Err(err) if err.code == CUDA_OOM => {
                    if !self.evict_vram()? {
                        return Ok(None);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Ok(None)
    }

    fn arena_slot(&mut self, bytes: usize) -> Result<Option<(u64, usize, Backing)>, GpuError> {
        if let Some(reused) = self.reuse_slot(bytes) {
            return Ok(Some(reused));
        }
        // Như `make_room`: chạm cap mà không có expert rảnh thì đánh dấu đầy và chịu thiếu.
        if self.cap == 0 || self.experts.len() >= self.cap {
            self.full = true;
            return Ok(None);
        }
        if self.arena.as_ref().is_some_and(|a| a.free() == 0) {
            self.grow_arena()?;
        }
        let arena = self.arena.as_mut().expect("arena_slot khi có arena");
        let stride = arena.stride;
        if let Some((ptr, backing)) = arena.take() {
            return Ok(Some((ptr, stride, backing)));
        }
        // VRAM hết: như R7 sau `make_room`, từ giờ dùng lại vùng của expert LRU.
        self.full = true;
        Ok(self.reuse_slot(bytes))
    }

    fn grow_arena(&mut self) -> Result<bool, GpuError> {
        let physical = self.expert_places();
        let Some(stride) = self.arena.as_ref().map(|a| a.stride) else {
            return Ok(false);
        };
        let floor = if self.ssm == 0 && !self.gdn_cpu {
            RESERVE + SSM_BUDGET
        } else {
            RESERVE
        };
        let remaining = self.cap.saturating_sub(physical);
        let tick = std::time::Instant::now();
        let free = self
            .dev
            .mem_free_near(floor.saturating_add(stride as u64))?;
        INS_INFO_US.fetch_add(tick.elapsed().as_micros() as u64, Relaxed);
        let mut n = arena::block_slots(free.saturating_sub(floor), stride, remaining);
        while n > 0 {
            let tick = std::time::Instant::now();
            let got = self.dev.alloc(n * stride);
            INS_ALLOC_US.fetch_add(tick.elapsed().as_micros() as u64, Relaxed);
            match got {
                Ok(base) => {
                    ARENA_ALLOC_N.fetch_add(1, Relaxed);
                    self.arena.as_mut().expect("arena").add_block(base, n);
                    return Ok(true);
                }
                Err(err) if err.code == CUDA_OOM => {
                    ARENA_OOM_N.fetch_add(1, Relaxed);
                    n /= 2;
                }
                Err(err) => return Err(err),
            }
        }
        Ok(false)
    }

    fn expert_places(&self) -> usize {
        let own = self
            .experts
            .values()
            .filter(|s| s.backing == Backing::Own)
            .count();
        self.arena.as_ref().map_or(0, Arena::capacity) + own
    }

    fn release_backing(&mut self, ptr: u64, backing: Backing) -> Result<(), GpuError> {
        match backing {
            Backing::Own => {
                if let Err(err) = self.dev.try_free_ptr(ptr) {
                    self.lost.push(ptr);
                    self.broken = true;
                    return Err(err);
                }
            }
            Backing::Arena { .. } => {
                if let Some(arena) = self.arena.as_mut() {
                    arena.put(backing);
                }
            }
        }
        Ok(())
    }

    fn evict_vram(&mut self) -> Result<bool, GpuError> {
        // Expert được thả (`users == 0`) ngay sau khi xếp MMA, kernel có thể còn đọc. Đợi card
        // trước rồi mới sửa sổ, cả khi không có arena. Đường này hiếm (chỉ khi VRAM hết).
        if let Err(err) = self.dev.drain() {
            self.broken = true;
            return Err(err);
        }
        if self.arena.is_none() {
            let Some(key) = lru_victim(self.lru_view(), 0) else {
                return Ok(false);
            };
            self.evict_key(key)?;
            EVICT.fetch_add(1, Relaxed);
            return Ok(true);
        }
        let arena = self.arena.as_mut().expect("arena");
        if let Some(at) = arena.empty_block() {
            return self.free_block(at);
        }
        let own = lru_victim(
            self.lru_view().filter(|(_, e)| e.backing == Backing::Own),
            0,
        );
        if let Some(key) = own {
            self.evict_key(key)?;
            EVICT.fetch_add(1, Relaxed);
            return Ok(true);
        }
        let Some(block) = reclaim_pick(self.lru_view().map(|(_, e)| e)) else {
            return Ok(false);
        };
        let keys: Vec<ExpertKey> = self
            .experts
            .iter()
            .filter(|(_, s)| matches!(s.backing, Backing::Arena { block: b, .. } if b == block))
            .map(|(k, _)| *k)
            .collect();
        for key in &keys {
            self.evict_key(*key)?;
        }
        EVICT.fetch_add(keys.len() as u64, Relaxed);
        ARENA_RECLAIM_KEYS.fetch_add(keys.len() as u64, Relaxed);
        self.free_block(block)
    }

    fn evict_key(&mut self, key: ExpertKey) -> Result<(), GpuError> {
        let Some(Slot { ptr, backing, .. }) = self.detach_expert(key) else {
            return Ok(());
        };
        match backing {
            Backing::Own => {
                if let Err(err) = self.dev.try_free_ptr(ptr) {
                    self.lost.push(ptr);
                    self.broken = true;
                    return Err(err);
                }
            }
            Backing::Arena { .. } => {
                if let Some(arena) = self.arena.as_mut() {
                    arena.put(backing);
                }
            }
        }
        Ok(())
    }

    fn free_block(&mut self, block: u32) -> Result<bool, GpuError> {
        let arena = self.arena.as_mut().expect("arena");
        let Some(base) = arena.empty_base(block) else {
            return Ok(false);
        };
        if let Err(err) = self.dev.try_free_ptr(base) {
            self.broken = true;
            return Err(err);
        }
        self.arena
            .as_mut()
            .expect("arena")
            .take_block(block)
            .expect("khối rỗng vừa trả driver");
        ARENA_RECLAIM_N.fetch_add(1, Relaxed);
        Ok(true)
    }

    fn lru_view(&self) -> impl Iterator<Item = (ExpertKey, LruEntry)> + '_ {
        self.experts.iter().map(|(k, s)| {
            (
                *k,
                LruEntry {
                    users: s.users,
                    bytes: s.bytes,
                    last: s.last,
                    backing: s.backing,
                    sole: s.sole,
                },
            )
        })
    }

    fn pick_victim(&mut self, bytes: usize) -> Option<ExpertKey> {
        let tick = std::time::Instant::now();
        let key = self.queued_victim(bytes);
        INS_SCAN_NS.fetch_add(tick.elapsed().as_nanos() as u64, Relaxed);
        key
    }

    fn queued_victim(&mut self, bytes: usize) -> Option<ExpertKey> {
        for fresh in [false, true] {
            if fresh {
                let free = self.lru_view().filter(|(_, e)| !e.sole);
                let mut all: Vec<_> = free.map(|(k, e)| (k, e.last)).collect();
                if all.len() > VICTIM_QUEUE {
                    all.select_nth_unstable_by_key(VICTIM_QUEUE, |&(_, last)| last);
                    all.truncate(VICTIM_QUEUE);
                }
                all.sort_unstable_by_key(|&(_, last)| last);
                self.victims = all.into();
            }
            while let Some((key, last)) = self.victims.pop_front() {
                match self.experts.get(&key).filter(|s| s.last == last) {
                    // Đã đẩy hoặc vừa dùng lại: giờ mới hơn mọi khoá còn trong hàng.
                    None => {}
                    Some(s) if s.users == 0 && s.bytes >= bytes => return Some(key),
                    Some(_) => {
                        // Đang bị giữ hoặc ô nhỏ hơn: lần sau vẫn có thể là nạn nhân cũ nhất.
                        self.victims.clear();
                        return lru_victim(self.lru_view(), bytes);
                    }
                }
            }
        }
        lru_victim(self.lru_view(), bytes)
    }

    fn acquire_cached(&mut self, key: ExpertKey) {
        let last = self.tick();
        let Some(slot) = self.experts.get_mut(&key) else {
            return;
        };
        slot.last = last;
        slot.users = slot.users.saturating_add(1);
    }

    fn release_cached(&mut self, key: ExpertKey) {
        let Some(slot) = self.experts.get_mut(&key) else {
            return;
        };
        slot.users = slot.users.saturating_sub(1);
    }

    fn stamp_cached(&mut self, key: ExpertKey) -> bool {
        if !self.experts.contains_key(&key) {
            return false;
        }
        let last = self.tick();
        let slot = self.experts.get_mut(&key).expect("expert vừa thấy");
        slot.last = last;
        true
    }

    fn detach_expert(&mut self, key: ExpertKey) -> Option<Slot> {
        let slot = self.experts.remove(&key)?;
        debug_assert_eq!(slot.users, 0, "chỉ đẩy expert rảnh");
        self.etab_note(key, None);
        for host in slot.host {
            if host.len == 0 {
                continue;
            }
            if self.by_host.get(&host).is_some_and(|loc| loc.key == key) {
                self.by_host.remove(&host);
            }
        }
        Some(slot)
    }

    fn bind_hosts(&mut self, key: ExpertKey, hosts: [HostKey; 3]) {
        let old = self
            .experts
            .get(&key)
            .map(|slot| slot.host)
            .unwrap_or([HostKey::default(); 3]);
        for host in old {
            if host.len == 0 || hosts.iter().any(|next| next == &host) {
                continue;
            }
            if self.by_host.get(&host).is_some_and(|loc| loc.key == key) {
                self.by_host.remove(&host);
            }
        }
        for (part, host) in hosts.into_iter().enumerate() {
            if host.len == 0 {
                continue;
            }
            if let Some(prev) = self.by_host.insert(host, Loc { key, part })
                && prev.key != key
                && let Some(other) = self.experts.get_mut(&prev.key)
                && other.host[prev.part] == host
            {
                other.host[prev.part] = HostKey::default();
            }
        }
        if let Some(slot) = self.experts.get_mut(&key) {
            slot.host = hosts;
        }
    }
}
