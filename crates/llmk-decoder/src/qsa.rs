//! Qwen Sparse Attention thu nhỏ: indexer top-k + KV ring (mốc 6c).

#[derive(Debug)]
pub enum QsaError {
    Shape,
    TopK,
}

impl std::fmt::Display for QsaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape => f.write_str(llmk_env::tr!(
                "qsa: kích thước không khớp",
                "qsa: size mismatch"
            )),
            Self::TopK => f.write_str(llmk_env::tr!(
                "qsa: top-k không hợp lệ",
                "qsa: invalid top-k"
            )),
        }
    }
}

impl std::error::Error for QsaError {}

/// KV ring tối đa `capacity` token đã chọn (metadata thật: 2048).
#[derive(Clone, Debug, PartialEq)]
pub struct QsaCache {
    pub k_ring: Vec<f32>,
    pub v_ring: Vec<f32>,
    pub len: usize,
    pub head: usize,
    pub capacity: usize,
    pub hidden: usize,
    pub last_selected: Vec<u32>,
}

impl QsaCache {
    pub fn new(hidden: usize, capacity: usize) -> Self {
        Self {
            k_ring: vec![0.0; hidden * capacity],
            v_ring: vec![0.0; hidden * capacity],
            len: 0,
            head: 0,
            capacity,
            hidden,
            last_selected: Vec::new(),
        }
    }

    fn slot_slice(ring: &[f32], hidden: usize, slot: usize) -> &[f32] {
        &ring[slot * hidden..(slot + 1) * hidden]
    }
}

pub struct QsaParams {
    pub top_k: usize,
    pub hidden: usize,
}

/// Ghi KV của bước hiện tại, chọn `top_k` slot cũ theo dot(x, K), attention FP32.
pub fn qsa_step(
    params: &QsaParams,
    cache: &mut QsaCache,
    x: &[f32],
    k_proj: &[f32],
    v_proj: &[f32],
    out: &mut [f32],
) -> Result<(), QsaError> {
    let h = params.hidden;
    if x.len() != h || out.len() != h || k_proj.len() != h || v_proj.len() != h {
        return Err(QsaError::Shape);
    }
    if params.top_k == 0 || params.top_k > cache.capacity {
        return Err(QsaError::TopK);
    }

    let write_slot = cache.head % cache.capacity;
    cache.k_ring[write_slot * h..(write_slot + 1) * h].copy_from_slice(k_proj);
    cache.v_ring[write_slot * h..(write_slot + 1) * h].copy_from_slice(v_proj);
    cache.head = (cache.head + 1) % cache.capacity;
    if cache.len < cache.capacity {
        cache.len += 1;
    }

    let lookback = cache.len.saturating_sub(1);
    if lookback == 0 {
        out.copy_from_slice(x);
        cache.last_selected = vec![];
        return Ok(());
    }

    let mut scores = Vec::with_capacity(lookback);
    let mut indices = Vec::with_capacity(lookback);
    for i in 0..lookback {
        let slot = (cache.head + cache.capacity - 2 - i) % cache.capacity;
        let k = QsaCache::slot_slice(&cache.k_ring, h, slot);
        let dot: f32 = x.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
        scores.push(dot);
        indices.push(slot as u32);
    }

    let mut order: Vec<usize> = (0..lookback).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| indices[a].cmp(&indices[b]))
    });
    let pick = params.top_k.min(lookback);
    cache.last_selected.clear();
    for &idx in order.iter().take(pick) {
        cache.last_selected.push(indices[idx]);
    }
    cache.last_selected.sort_unstable();

    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exp_sum = 0f32;
    let mut weights = vec![0f32; lookback];
    for (w, &s) in weights.iter_mut().zip(scores.iter()) {
        *w = (s - max).exp();
        exp_sum += *w;
    }
    if exp_sum > 0.0 {
        for w in &mut weights {
            *w /= exp_sum;
        }
    }

    out.fill(0.0);
    for i in 0..lookback {
        let slot = indices[i] as usize;
        let v = QsaCache::slot_slice(&cache.v_ring, h, slot);
        for (o, &vi) in out.iter_mut().zip(v.iter()) {
            *o += weights[i] * vi;
        }
    }
    for i in 0..h {
        out[i] += x[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_step_passes_through() {
        let mut cache = QsaCache::new(2, 4);
        let params = QsaParams {
            top_k: 2,
            hidden: 2,
        };
        let x = [1.0, 2.0];
        let mut out = [0.0; 2];
        qsa_step(&params, &mut cache, &x, &x, &x, &mut out).unwrap();
        assert_eq!(out, x);
    }
}
