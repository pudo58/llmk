//! Chèn expert vào cache VRAM: chép phần thật của blob, gắn lại bản đã có, chọn nạn nhân LRU.

use super::*;

pub(super) fn copied_resident(rt: &Runtime, bytes: &[u8]) -> Option<DevMat> {
    let mat = rt.resident.get(&HostKey::of(bytes))?;
    Some(DevMat {
        ptr: mat.ptr,
        rows: mat.rows,
        cols: mat.cols,
        kind: mat.kind,
    })
}

pub(super) fn rebind_hit(job: &ExpertJob<'_>) -> Result<Option<ExpertHold>, GpuError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    // R8i: expert đã có trên card cũng không được nhận khi runtime hỏng (xem `insert_expert`).
    rt.ensure_healthy()?;
    if !rt.experts.contains_key(&job.key) {
        return Ok(None);
    }
    let hosts = host_keys(job)?;
    rt.bind_hosts(job.key, hosts);
    rt.acquire_cached(job.key);
    Ok(Some(ExpertHold { key: job.key }))
}

pub(super) fn insert_expert(
    job: &ExpertJob<'_>,
    upload: ExpertUpload<'_>,
) -> Result<Option<ExpertHold>, GpuError> {
    let tag = super::prefetch::prefetch_tag(job.key);
    let pieces = upload.pieces;
    insert_with(job, upload, &mut |rt, ptr, raw| {
        if raw.is_empty() {
            return rt.dev.upload_gather(ptr, &pieces);
        }
        if rt.dev.prefetch_take(tag, ptr, raw.len())? {
            return Ok(());
        }
        rt.dev.upload_queued(ptr, raw)
    })
}

/// Lệnh xếp byte expert vào ô `ptr` vừa cấp.
pub(super) type SendBytes<'s, 'a> =
    &'s mut dyn FnMut(&mut Runtime, u64, &'a [u8]) -> Result<(), GpuError>;

/// Chèn như `insert_expert`, byte của expert đi qua `send`.
pub(super) fn insert_with<'a>(
    job: &ExpertJob<'a>,
    upload: ExpertUpload<'a>,
    send: SendBytes<'_, 'a>,
) -> Result<Option<ExpertHold>, GpuError> {
    let hosts = host_keys(job)?;
    // Giữ cỡ slot của catalog cho cả arena và Own. DMA chỉ cần gate, up, down.
    let ExpertUpload { parts, raw, pieces } = upload;
    let used: usize = pieces.iter().map(|piece| piece.len()).sum();
    let bytes = if raw.is_empty() { used } else { job.blob.len() };
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    rt.ensure_healthy()?;
    if rt.experts.contains_key(&job.key) {
        rt.bind_hosts(job.key, hosts);
        rt.acquire_cached(job.key);
        return Ok(Some(ExpertHold { key: job.key }));
    }
    // Cache đầy: lấy luôn vùng nhớ của expert ít dùng nhất. `cuMemFree` đồng bộ cả card;
    // copy vào slot cũ chỉ chạy sau các kernel đã xếp (xem `Device::upload_queued`).
    let room_tick = std::time::Instant::now();
    let arena = rt.arena.as_ref().is_some_and(|a| bytes <= a.stride);
    if rt.arena.is_some() && !arena {
        ARENA_BYPASS.fetch_add(1, Relaxed);
    }
    let got = if arena {
        rt.arena_slot(bytes)?
    } else {
        rt.own_slot(bytes)?
    };
    let Some((ptr, slot_bytes, backing)) = got else {
        note_oom();
        return Ok(None);
    };
    INS_ROOM_US.fetch_add(room_tick.elapsed().as_micros() as u64, Relaxed);
    let up_tick = std::time::Instant::now();
    let sent = send(rt, ptr, raw);
    if let Err(err) = sent {
        // DMA có thể đã xếp trước khi lỗi. Chỉ trả ô khi đợi được cả hai stream; không thì cách
        // ly ô và đánh dấu runtime hỏng, để không expert nào khác nhận vùng còn DMA dở.
        if let Err(sync) = rt.dev.drain() {
            match backing {
                Backing::Own => rt.lost.push(ptr),
                Backing::Arena { .. } => {}
            }
            rt.broken = true;
            return Err(GpuError::cuda(
                err.code,
                llmk_env::text!(
                    "{}; đợi card để phục hồi cũng lỗi: {}",
                    "{}; waiting for the card to recover also failed: {}",
                    err.msg,
                    sync.msg
                ),
            ));
        }
        if let Err(free) = rt.release_backing(ptr, backing) {
            return Err(GpuError::cuda(
                err.code,
                llmk_env::text!(
                    "{}; trả chỗ của expert cũng lỗi: {}",
                    "{}; freeing the expert's slot also failed: {}",
                    err.msg,
                    free.msg
                ),
            ));
        }
        return Err(err);
    }
    INS_UP_US.fetch_add(up_tick.elapsed().as_micros() as u64, Relaxed);
    PAD_SKIP_BYTES.fetch_add((bytes - used) as u64, Relaxed);
    let key = job.key;
    let last = rt.tick();
    rt.experts.insert(
        key,
        Slot {
            ptr,
            bytes: slot_bytes,
            host: [HostKey::default(); 3],
            parts,
            last,
            users: 1,
            backing,
            sole: false,
        },
    );
    rt.etab_note(key, Some((ptr, parts)));
    rt.bind_hosts(key, hosts);
    Ok(Some(ExpertHold { key }))
}

/// Trạng thái LRU của một slot, tách khỏi `Slot` để test chọn nạn nhân không cần GPU.
#[derive(Clone, Copy, Debug)]
pub(super) struct LruEntry {
    pub(super) users: u32,
    pub(super) bytes: usize,
    pub(super) last: u64,
    pub(super) backing: Backing,
    pub(super) sole: bool,
}

/// Nạn nhân LRU: không ai giữ, ít nhất `bytes` byte, `last` nhỏ nhất; hoà thì phần tử gặp trước. Bản duy
/// nhất chỉ bị chọn khi hết expert khác.
pub(super) fn lru_victim<K: Copy>(
    slots: impl Iterator<Item = (K, LruEntry)>,
    bytes: usize,
) -> Option<K> {
    slots
        .filter(|(_, e)| e.users == 0 && e.bytes >= bytes)
        .min_by_key(|(_, e)| (e.sole, e.last))
        .map(|(k, _)| k)
}

/// R8: khối arena nên trả driver khi thiếu VRAM: mọi expert trong khối đều rảnh, và lần dùng gần
/// nhất của cả khối cũ nhất (khối ít bản duy nhất trước); hoà thì ít expert hơn, rồi chỉ số khối nhỏ hơn.
pub(super) fn reclaim_pick(slots: impl Iterator<Item = LruEntry>) -> Option<u32> {
    // Khối -> (số bản duy nhất, lần dùng mới nhất, số expert, có expert đang được giữ).
    let mut blocks: HashMap<u32, (usize, u64, usize, bool)> = HashMap::new();
    for e in slots {
        if let Backing::Arena { block, .. } = e.backing {
            let b = blocks.entry(block).or_default();
            b.0 += usize::from(e.sole);
            b.1 = b.1.max(e.last);
            b.2 += 1;
            b.3 |= e.users > 0;
        }
    }
    blocks
        .into_iter()
        .filter(|(_, b)| !b.3)
        .min_by_key(|&(at, b)| (b.0, b.1, b.2, at))
        .map(|(at, _)| at)
}

pub(super) struct ExpertUpload<'a> {
    pub(super) parts: [Part; 3],
    /// Byte của cả ba ma trận khi chúng nằm liền nhau; rỗng khi rời nhau (`session/spread.rs`).
    pub(super) raw: &'a [u8],
    pub(super) pieces: [&'a [u8]; 3],
}

pub(super) fn parts_of<'a>(job: &ExpertJob<'a>) -> Result<Option<ExpertUpload<'a>>, GpuError> {
    if job.hidden == 0 || job.intermediate == 0 || job.part_lens.len() < 3 {
        return Err(GpuError::msg(llmk_env::tr!("expert rỗng", "empty expert")));
    }
    let specs = [
        (job.intermediate, job.hidden, job.types[0], job.part_lens[0]),
        (job.intermediate, job.hidden, job.types[1], job.part_lens[1]),
        (job.hidden, job.intermediate, job.types[2], job.part_lens[2]),
    ];
    let mut parts = [Part {
        offset: 0,
        rows: 0,
        cols: 0,
        kind: 0,
    }; 3];
    let mut at = 0usize;
    for (part, (rows, cols, ty, len)) in parts.iter_mut().zip(specs) {
        let Some((kind, block)) = quant_of(ty) else {
            return Ok(None);
        };
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::msg(llmk_env::tr!("tràn expert", "expert overflow")))?;
        if elems == 0 || !elems.is_multiple_of(256) {
            return Err(GpuError::msg(llmk_env::tr!(
                "expert không chia hết khối 256",
                "expert is not a multiple of 256-element blocks"
            )));
        }
        let expect = elems / 256 * block;
        if len != expect {
            return Err(GpuError::msg(llmk_env::tr!(
                "byte expert lệch khối",
                "expert bytes do not match the block"
            )));
        }
        *part = Part {
            offset: at,
            rows,
            cols,
            kind,
        };
        at = at
            .checked_add(len)
            .ok_or_else(|| GpuError::msg(llmk_env::tr!("tràn expert", "expert overflow")))?;
    }
    let pieces = split3(job.blob, job.part_lens).map_err(GpuError::msg)?;
    let joined = pieces[0].as_ptr() == job.blob.as_ptr();
    Ok(Some(ExpertUpload {
        parts,
        raw: if joined { &job.blob[..at] } else { &[] },
        pieces,
    }))
}

pub(super) fn quant_of(ty: GemvDType) -> Option<(u32, usize)> {
    match ty {
        GemvDType::Q4K => Some((0, 144)),
        GemvDType::Q6K => Some((1, 210)),
        // Chỉ `rt/fp4.rs` tính được dạng này: `expert_mats` không nhận nó.
        GemvDType::Mxfp4 => Some((2, 136)),
        _ => None,
    }
}

pub(super) fn host_keys(job: &ExpertJob<'_>) -> Result<[HostKey; 3], GpuError> {
    let slices = split3(job.blob, job.part_lens).map_err(GpuError::msg)?;
    Ok(slices.map(HostKey::of))
}

pub(super) fn split3<'a>(blob: &'a [u8], lens: &[usize]) -> Result<[&'a [u8]; 3], String> {
    llmk_core::expert_parts(blob, lens).ok_or_else(|| {
        llmk_env::tr!(
            "expert ngắn hơn catalog",
            "expert is shorter than in the catalog"
        )
        .into()
    })
}

pub(super) fn f32_slice_bytes(src: &[f32]) -> &[u8] {
    // SAFETY: slice f32 đã khởi tạo; đọc nguyên byte little-endian, cùng thời gian sống.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), std::mem::size_of_val(src)) }
}

pub(super) fn u16_bytes(src: &[u16]) -> &[u8] {
    // SAFETY: slice u16 đã khởi tạo; copy nguyên byte little-endian lên device.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), src.len().saturating_mul(2)) }
}
