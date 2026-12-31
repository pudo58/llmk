//! Đoán expert mà các lớp sau sẽ chọn, để đọc từ SSD trong lúc lớp này còn đang tính.
//!
//! Residual đổi ít sau mỗi lớp, nên đầu vào MoE của lớp này, đưa qua norm và router của lớp sau, đã cho gần đúng
//! các expert lớp sau chọn. Đoán chỉ quyết định đọc gì sớm; router thật vẫn chọn expert.

use super::super::weights::LayerWeights;
use super::*;
use llmk_consts::decoder::exp::ffn::SOON_GAPS;

/// Expert đoán cho các lớp sau `layer`, lớp gần trước, bỏ các expert đang ở trên card. `x` là đầu vào MoE của
/// `layer`, đã qua norm.
pub(super) fn foresee(
    session: &Session,
    cfg: &ExpConfig,
    layers: &[LayerWeights],
    layer: usize,
    x: &[f32],
) -> Result<Vec<ExpertKey>, ExpError> {
    let mut out = Vec::with_capacity(SOON_GAPS.len() * cfg.top_k);
    let mut logits = vec![0f32; cfg.experts];
    let mut seen = vec![0f32; cfg.hidden];
    let own = &layers[layer].hc_ffn.norm_f32;
    let later = layers.iter().enumerate().skip(layer + 1);
    for ((at, next), gap) in later.zip(SOON_GAPS) {
        // Đổi trọng số norm của lớp này sang của lớp sau.
        let norms = own.iter().zip(&next.hc_ffn.norm_f32);
        for ((y, x), (from, to)) in seen.iter_mut().zip(x).zip(norms) {
            *y = if *from == 0.0 { 0.0 } else { x * to / from };
        }
        let w = &next.ffn;
        let router = w.router_bytes(session);
        llmk_cpu::gemv_f32(router, cfg.experts, cfg.hidden, &seen, &mut logits)?;
        add_router_bias(w, &mut logits);
        let keys = sure(&logits, cfg.top_k, gap).map(|expert| ExpertKey {
            layer: at as u32,
            expert,
        });
        out.extend(keys.filter(|key| !crate::gpu::expert_cached(*key)));
    }
    Ok(out)
}

/// Các expert trong `k` điểm cao nhất mà hơn điểm thứ `k + 1` quá `gap`.
fn sure(logits: &[f32], k: usize, gap: f32) -> impl Iterator<Item = u32> {
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    let score = |id: u32| logits[id as usize];
    let bar = if k < order.len() {
        let (_, next, _) = order.select_nth_unstable_by(k, |a, b| score(*b).total_cmp(&score(*a)));
        score(*next) + gap
    } else {
        f32::NEG_INFINITY
    };
    order.truncate(k);
    order.retain(|&id| score(id) > bar);
    order.into_iter()
}

#[test]
fn only_clear_favourites_are_read_early() {
    let logits = [0.0, 3.0, 1.0, 2.0, 1.05, -1.0];
    let pick = |k, gap| {
        let mut ids: Vec<u32> = sure(&logits, k, gap).collect();
        ids.sort_unstable();
        ids
    };
    // Điểm thứ tư là 1,0.
    assert_eq!(pick(3, 0.1), [1, 3]);
    assert_eq!(pick(3, 0.01), [1, 3, 4]);
    assert_eq!(pick(3, 9.0), []);
    assert_eq!(pick(9, 0.1), [0, 1, 2, 3, 4, 5]);
}
