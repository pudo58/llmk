//! Router của lô prefill (từng token, nhiều token, theo lô) và giữ ấm expert.

use super::*;

/// Prefill theo lô chỉ chạy khi router nằm trên card (L16).
pub(crate) fn chunk_ready(cfg: &ExpConfig) -> bool {
    gpu_route_on() && cfg.experts == 256 && cfg.top_k == 8
}

/// Một token của lô sau pha router: đầu ra trên card (chưa có expert trượt), kết quả router
/// (`[id; 8] [trọng số; 8] [trúng; 8]`) và `x` cho expert trượt.
pub(crate) struct ChunkTok {
    pub y: u64,
    pub(super) rb: [u32; 25],
    pub(super) x: Vec<f32>,
    /// Bước A2: `x` đã nằm trên card (căn 16 byte) cho expert trượt; 0 là chép từ `x`.
    pub(super) xd: u64,
}

/// Bước 1: đưa expert trong cửa sổ cuối prompt về đầu LRU của cache RAM theo lần dùng gần nhất
/// (cũ tới mới), tối đa sức chứa trừ 64 slot. Expert chưa có trong RAM được đọc (song song, như đuôi cũ từng đọc), để
/// decode ở mức RAM nhỏ (8 GiB) không trượt RAM nhiều. Trả số expert đã đọc từ SSD.
pub(crate) fn warm_ram(session: &mut Session, keys: &[ExpertKey]) -> Result<usize, ExpError> {
    let cap = session.expert_cache().capacity().saturating_sub(64);
    let keys = &keys[keys.len().saturating_sub(cap)..];
    let mut read = 0usize;
    for chunk in keys.chunks(256) {
        read += chunk
            .iter()
            .filter(|k| !session.expert_cache().contains(**k))
            .count();
        session.with_experts(chunk, |_| Ok(()))?;
    }
    Ok(read)
}

pub(super) fn upload_from_ram(
    session: &mut Session,
    cfg: &ExpConfig,
    w: &FfnWeights,
    k: ExpertKey,
) -> Result<bool, ExpError> {
    if !session.expert_cache().contains(k) {
        return Ok(false);
    }
    Ok(session.with_expert(k, |blob| {
        crate::gpu::hold_expert(crate::gpu::ExpertJob {
            key: k,
            blob,
            part_lens: &w.part_lens,
            types: w.types,
            hidden: cfg.hidden,
            intermediate: cfg.ffn,
        })
        .map(|hold| hold.is_some())
        .map_err(|err| SessionError::ExpertLayout(err.to_string()))
    })?)
}

/// Bước 1: làm nóng cache expert trên card sau prefill theo lô, thay cho đuôi chạy từng token.
/// `keys` xếp từ nguội tới nóng: expert nóng nhất chèn sau cùng nên đứng ở đầu MRU. Chỉ dùng
/// expert đã nằm trong cache RAM: không đọc thêm SSD, Standby List không đổi. Trả
/// (chép lên card, đã trên card, bỏ qua).
pub(crate) fn warm(
    session: &mut Session,
    cfg: &ExpConfig,
    ffns: &[&FfnWeights],
    keys: &[ExpertKey],
) -> Result<(usize, usize, usize), ExpError> {
    let (mut up, mut touched, mut skipped) = (0usize, 0usize, 0usize);
    for &k in keys {
        if crate::gpu::expert_cached(k) {
            crate::gpu::touch_experts(&[k]);
            touched += 1;
            continue;
        }
        let Some(w) = ffns.get(k.layer as usize) else {
            skipped += 1;
            continue;
        };
        if upload_from_ram(session, cfg, w, k)? {
            up += 1;
        } else {
            skipped += 1;
        }
    }
    Ok((up, touched, skipped))
}

/// Pha 1 của MoE theo lô: router + expert trúng + shared xếp lên card như `step_dev` (L16),
/// expert trượt để dành cho `chunk_cpu` gom cả lô.
pub(crate) fn chunk_route(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    x_dev: u64,
    inject: &mut [f32],
    defer: u64,
) -> Result<ChunkTok, ExpError> {
    let hidden = cfg.hidden;
    let intermediate = cfg.ffn;
    let mut since = std::time::Instant::now();
    let shared = {
        let [gate, up, down] = w.shared.map(|m| m.bytes(session));
        crate::gpu::lookup_shared(gate, up, down, intermediate, hidden)
    }
    .ok_or_else(|| ExpError::Layout(format!("shared expert lớp {layer} không ở card")))?;
    let router = w.router.bytes(session);
    let mut x = vec![0f32; hidden];
    // M3: `defer != 0`: kết quả router + HC chép sang ô device của token, không đợi card;
    // `chunk_collect` đọc cả lớp một lần.
    crate::gpu::set_route_defer(defer);
    let routed = crate::gpu::moe_gpu_dev(
        router,
        layer,
        x_dev,
        hidden,
        shared,
        &w.shared_gate,
        w.types,
        inject,
        &mut x,
    );
    crate::gpu::set_route_defer(0);
    let (y, rb) =
        routed?.ok_or_else(|| ExpError::Layout(format!("router lớp {layer} rời card")))?;
    moe_tick(0, &mut since);
    if defer != 0 {
        return Ok(ChunkTok {
            y,
            rb,
            x: Vec::new(),
            xd: 0,
        });
    }
    let hits: Vec<ExpertKey> = (0..8)
        .filter(|&i| rb[16 + i] != 0)
        .map(|i| ExpertKey {
            layer: layer as u32,
            expert: rb[i],
        })
        .collect();
    crate::gpu::touch_experts(&hits);
    moe_tick(1, &mut since);
    moe_tick(2, &mut since);
    Ok(ChunkTok { y, rb, x, xd: 0 })
}

/// D5: pha router + expert trúng của cả lô trong lượt kiểm. Hàm trả về ngay khi card chọn
/// expert xong, các GEMV expert trúng còn chạy, nên `chunk_cpu` tính song song với card. Kết quả
/// từng token trùng bit với `chunk_route`. `bufs = (x, inj, rb, ys)` trên card: `x` là
/// `[n, hidden]` và `inj` là `[n, hc]` do HC theo lô ghi, `rb` nhận 128 byte mỗi token, `ys`
/// (`[n, hidden]`) nhận đầu ra của expert trúng + shared. `None`: card không chạy được, chưa
/// xếp lệnh nào, caller về `chunk_route` từng token.
pub(crate) fn chunk_route_many(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    (x, inj, rb, ys): (u64, u64, u64, u64),
    n: usize,
    inject: &mut [f32],
) -> Result<Option<Vec<ChunkTok>>, ExpError> {
    let hidden = cfg.hidden;
    let mut since = std::time::Instant::now();
    let shared = {
        let [gate, up, down] = w.shared.map(|m| m.bytes(session));
        crate::gpu::lookup_shared(gate, up, down, cfg.ffn, hidden)
    }
    .ok_or_else(|| ExpError::Layout(format!("shared expert lớp {layer} không ở card")))?;
    let router = w.router.bytes(session);
    if inject.len() != n * cfg.hc {
        return Err(ExpError::Layout("inject của lô lệch kích thước".into()));
    }
    let mut early = vec![0f32; n * (32 + cfg.hc + hidden)];
    if !crate::gpu::moe_gpu_many(
        router,
        layer,
        hidden,
        shared,
        &w.shared_gate,
        w.types,
        (x, rb, ys),
        n,
        (inj, cfg.hc),
        &mut early,
    )? {
        return Ok(None);
    }
    let (words, rest) = early.split_at(n * 32);
    let (inj_host, mixed) = rest.split_at(n * cfg.hc);
    inject.copy_from_slice(inj_host);
    let mut toks = Vec::with_capacity(n);
    for t in 0..n {
        let mut rb = [0u32; 25];
        for (i, word) in rb.iter_mut().enumerate() {
            *word = words[t * 32 + i].to_bits();
        }
        let hits: Vec<ExpertKey> = (0..8)
            .filter(|&i| rb[16 + i] != 0)
            .map(|i| ExpertKey {
                layer: layer as u32,
                expert: rb[i],
            })
            .collect();
        crate::gpu::touch_experts(&hits);
        toks.push(ChunkTok {
            y: ys + (t * hidden * 4) as u64,
            rb,
            x: mixed[t * hidden..(t + 1) * hidden].to_vec(),
            xd: 0,
        });
    }
    moe_tick(0, &mut since);
    Ok(Some(toks))
}

/// Bước A2: pha 1 của MoE cho cả lô một lần. `bufs = (x, inj, ys)` trên card: `x` là
/// `[n, hidden]` (mixed của HC), `inj` là `[n, hc]`, `ys` (`[n, hidden]`) nhận đầu ra
/// shared đã nhân gain. Mọi expert routed báo trượt nên `chunk_cpu` tính hết (prefill ở
/// 24 GiB vốn không có expert trúng). `inject` (`[n, hc]`) cho combine. `None` khi card
/// không chạy được; caller về `chunk_route` từng token.
pub(crate) fn chunk_route_batch(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    (x, inj, ys): (u64, u64, u64),
    n: usize,
    inject: &mut [f32],
) -> Result<Option<Vec<ChunkTok>>, ExpError> {
    let hidden = cfg.hidden;
    let intermediate = cfg.ffn;
    let mut since = std::time::Instant::now();
    let shared = {
        let [gate, up, down] = w.shared.map(|m| m.bytes(session));
        crate::gpu::lookup_shared(gate, up, down, intermediate, hidden)
    }
    .ok_or_else(|| ExpError::Layout(format!("shared expert lớp {layer} không ở card")))?;
    let router = w.router.bytes(session);
    let mut rbs = vec![[0u32; 25]; n];
    // Lấy inject trước, tránh dev_read xả stream sau khi đã xếp shared.
    let early = n >= 1024 && llmk_env::GPU_SHARED_DMA.on();
    if early {
        crate::gpu::dev_read(inj, inject)?;
    }
    if !crate::gpu::moe_route_batch(router, x, hidden, shared, &w.shared_gate, ys, &mut rbs)? {
        return Ok(None);
    }
    // F: bỏ DtoH của toàn bộ activation nếu cả hai đường expert dùng x_dev.
    // Hàng nào thực sự rơi về CPU được lấy riêng ngay trước routed_batched.
    let lazy = crate::gpu::dense_stage() >= 7 && chunk_gpu_on() && !chunk_gemm_on();
    let mut mixed = Vec::new();
    if !lazy {
        mixed.resize(n * hidden, 0.);
        crate::gpu::dev_read(x, &mut mixed)?;
    }
    if !early {
        crate::gpu::dev_read(inj, inject)?;
    }
    let toks = rbs
        .into_iter()
        .enumerate()
        .map(|(t, rb)| ChunkTok {
            y: ys + (t * hidden * 4) as u64,
            rb,
            x: if lazy {
                Vec::new()
            } else {
                mixed[t * hidden..(t + 1) * hidden].to_vec()
            },
            xd: x + (t * hidden * 4) as u64,
        })
        .collect();
    moe_tick(0, &mut since);
    Ok(Some(toks))
}

/// M3: đọc kết quả router hoãn của cả lớp (một lần đợi card), điền `rb`/`x` từng token,
/// `inject` (`[n, hc]`) cho combine, rồi cập nhật LRU expert trúng như `chunk_route`.
pub(crate) fn chunk_collect(
    cfg: &ExpConfig,
    layer: usize,
    toks: &mut [ChunkTok],
    base: u64,
    inject: &mut [f32],
) -> Result<(), ExpError> {
    let hidden = cfg.hidden;
    let mut since = std::time::Instant::now();
    let mut rbs = vec![[0u32; 25]; toks.len()];
    let mut mixed = vec![0f32; toks.len() * hidden];
    crate::gpu::route_slots_read(base, &mut rbs, inject, &mut mixed)?;
    for (t, tok) in toks.iter_mut().enumerate() {
        tok.rb = rbs[t];
        tok.x = mixed[t * hidden..(t + 1) * hidden].to_vec();
        let hits: Vec<ExpertKey> = (0..8)
            .filter(|&i| tok.rb[16 + i] != 0)
            .map(|i| ExpertKey {
                layer: layer as u32,
                expert: tok.rb[i],
            })
            .collect();
        crate::gpu::touch_experts(&hits);
    }
    moe_tick(0, &mut since);
    Ok(())
}

impl ChunkTok {
    /// 8 ID expert router chọn cho token (có sau `chunk_route`/`chunk_collect`).
    pub(crate) fn ids(&self) -> &[u32] {
        &self.rb[..8]
    }
}
