//! Ước lượng thời gian một token từ `FilePlan` + băng thông đo được (`docs/DINH_LY_TOI_UU.md`).

use crate::gguf::GgufIndex;

use super::file::{ExpertUnit, FilePlan};
use super::perf::{
    Bandwidths, PreloadRank, RoutedLoad, feasible_misses, feasible_misses_hierarchy,
    feasible_misses_sequential, hierarchy_lower_nanos, hierarchy_overlap_gain_nanos,
    hierarchy_sequential_nanos, hierarchy_transfer, preload_rank,
};
use llmk_consts::engine::plan::estimate::NANOS_PER_SEC;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanTokenEstimate {
    pub bandwidth: Bandwidths,
    pub hot_bytes_per_token: u64,
    pub row_bytes_per_token: u64,
    pub expert_unit_bytes: u64,
    pub routed_accesses: u64,
    pub nanos_all_hits: Option<u128>,
    pub nanos_all_misses_hierarchy: Option<u128>,
    pub nanos_all_misses_sequential: Option<u128>,
    pub overlap_gain_all_miss_nanos: Option<u128>,
    pub tokens_per_sec_lower_all_miss: Option<u64>,
    pub tokens_per_sec_lower_all_hit: Option<u64>,
    /// Cận lạc quan (`T_lower`): SSD chồng hoàn toàn với RAM. Chỉ để in trần.
    pub feasible_misses_bound_at_1s: Option<(u64, u64)>,
    /// Ngân sách thận trọng (`T_seq`): SSD và RAM nối tiếp. Dùng để lập kế hoạch.
    pub feasible_misses_budget_at_1s: Option<(u64, u64)>,
    pub feasible_misses_swap_at_1s: Option<(u64, u64)>,
    pub preload_rank: Option<PreloadRank>,
}

pub fn bandwidths_from_probe(
    ram_gib_per_sec: f64,
    direct_read: Result<f64, &str>,
) -> Option<Bandwidths> {
    if ram_gib_per_sec <= 0.0 {
        return None;
    }
    let ram = (ram_gib_per_sec * (1u64 << 30) as f64) as u64;
    if ram == 0 {
        return None;
    }
    let ssd = match direct_read {
        Ok(rate) if rate > 0.0 => rate as u64,
        _ => ram,
    };
    Some(Bandwidths {
        ram_bytes_per_sec: ram,
        ssd_bytes_per_sec: ssd.max(1),
    })
}

pub fn plan_token_estimate(
    index: &GgufIndex,
    plan: &FilePlan,
    ram_bytes: u64,
    bw: Bandwidths,
) -> Option<PlanTokenEstimate> {
    if plan.unit != ExpertUnit::PerExpert {
        return None;
    }
    let selected = plan.expert_read_if_all_miss?;
    let support = plan.support_bytes_per_token?;
    let row = plan.row_bytes_per_token;
    let hot = support.checked_sub(row)?.checked_sub(selected)?;
    let layers = super::file::moe_layer_count(index)?;
    let top_k = index.meta_u64_any(&[
        "llama.expert_used_count",
        "qwen4.expert_used_count",
        "qwen4exp.expert_used_count",
        "qwen35moe.expert_used_count",
    ])?;
    let routed_accesses = layers.checked_mul(top_k)?;
    if routed_accesses == 0 {
        return None;
    }
    // Lớp Q4_K và Q6_K không cùng kích thước: lấy trần trung bình.
    let expert_unit = selected.div_ceil(routed_accesses);
    if expert_unit == 0 {
        return None;
    }

    let hit_transfer = hierarchy_transfer(hot, row, expert_unit, routed_accesses, 0)?;
    let miss_transfer =
        hierarchy_transfer(hot, row, expert_unit, routed_accesses, routed_accesses)?;
    let nanos_hit = hierarchy_lower_nanos(hit_transfer, bw);
    let nanos_miss = hierarchy_lower_nanos(miss_transfer, bw);
    let nanos_seq = hierarchy_sequential_nanos(miss_transfer, bw);
    let overlap = hierarchy_overlap_gain_nanos(miss_transfer, bw);

    let to_tps =
        |nanos: Option<u128>| nanos.and_then(|n| u64::try_from(NANOS_PER_SEC.checked_div(n)?).ok());

    let load = RoutedLoad {
        hot_ram_bytes: hot,
        expert_bytes: expert_unit,
        accesses: routed_accesses,
        ngram_ssd_bytes: row,
    };

    let spare = ram_bytes.saturating_sub(plan.pinned_bytes);
    let preload = preload_rank(plan.expert_pool_bytes, spare, bw);

    Some(PlanTokenEstimate {
        bandwidth: bw,
        hot_bytes_per_token: hot,
        row_bytes_per_token: row,
        expert_unit_bytes: expert_unit,
        routed_accesses,
        nanos_all_hits: nanos_hit,
        nanos_all_misses_hierarchy: nanos_miss,
        nanos_all_misses_sequential: nanos_seq,
        overlap_gain_all_miss_nanos: overlap,
        tokens_per_sec_lower_all_miss: to_tps(nanos_miss),
        tokens_per_sec_lower_all_hit: to_tps(nanos_hit),
        feasible_misses_bound_at_1s: feasible_misses_hierarchy(
            hot,
            row,
            expert_unit,
            routed_accesses,
            bw,
            NANOS_PER_SEC,
        ),
        feasible_misses_budget_at_1s: feasible_misses_sequential(
            hot,
            row,
            expert_unit,
            routed_accesses,
            bw,
            NANOS_PER_SEC,
        ),
        feasible_misses_swap_at_1s: feasible_misses(load, bw, NANOS_PER_SEC),
        preload_rank: preload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, OutValue, TensorOut, write_gguf};
    use crate::plan::plan_file;

    #[test]
    fn estimate_on_small_moe_gguf() {
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(2)),
            ("llama.expert_count".into(), OutValue::U32(4)),
            ("llama.expert_used_count".into(), OutValue::U32(2)),
        ];
        let mut expert = vec![0u8; 800];
        expert[0] = 1;
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 10],
                ty: GgmlType::F32,
                data: vec![0; 160],
            },
            TensorOut {
                name: "output.weight".into(),
                dims: vec![10, 4],
                ty: GgmlType::F32,
                data: vec![0; 160],
            },
            TensorOut {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![200],
                ty: GgmlType::F32,
                data: expert.clone(),
            },
            TensorOut {
                name: "blk.1.ffn_gate_exps.weight".into(),
                dims: vec![200],
                ty: GgmlType::F32,
                data: expert,
            },
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-est-{}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = crate::gguf::open(&path).unwrap();
        let ram = 50_000u64;
        let plan = plan_file(&index, ram, 0).unwrap();
        let bw = Bandwidths {
            ram_bytes_per_sec: 10_000_000_000,
            ssd_bytes_per_sec: 1_000_000_000,
        };
        let est = plan_token_estimate(&index, &plan, ram, bw).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(est.routed_accesses, 4);
        assert!(
            est.tokens_per_sec_lower_all_miss.unwrap() < est.tokens_per_sec_lower_all_hit.unwrap()
        );
        let bound = est.feasible_misses_bound_at_1s.unwrap().1;
        let swap = est.feasible_misses_swap_at_1s.unwrap().1;
        let budget = est.feasible_misses_budget_at_1s.unwrap().1;
        assert!(bound >= swap && swap >= budget);
    }
}
