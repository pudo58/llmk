//! Ngân sách RAM: đơn vị byte, quyết định cache, và công thức worst-case.

mod auto;
mod bytes;
mod decide;
mod error;
mod estimate;
mod file;
mod perf;
mod theorem;

pub use auto::{AutoRam, Machine, RamNeed, pick_ram};
pub use bytes::parse_bytes;
pub use decide::{Decision, ExpertMode, MemoryNeed, decide};
pub use error::PlanError;
pub use estimate::{PlanTokenEstimate, bandwidths_from_probe, plan_token_estimate};
pub use file::{ExpertUnit, FilePlan, plan_file};
pub use perf::{
    Bandwidths, HierarchyTransfer, PinLayout, PreloadRank, RoutedLoad, SpareSplit, TokenTraffic,
    bandwidth_bound, compare_slot_to_ngram, expert_ram_matching_preload, feasible_misses,
    feasible_misses_hierarchy, feasible_misses_sequential, finishes_within, gathered_bytes,
    hierarchy_lower_nanos, hierarchy_overlap_gain_nanos, hierarchy_sequential_nanos,
    hierarchy_transfer, hits_to_beat_ngram, misses_matching_preload, moe_expert_bytes,
    one_reader_covers, optimal_spare_split, pinned_traffic, preload_rank, quant_speed_ratio,
    ram_bytes_to_hide, ssd_fully_hidden, support_bytes, token_nanos, token_traffic,
    wasted_prefetch_bytes,
};
pub use theorem::{blocks_to_guarantee, guaranteed_blocks, worst_case_read_bytes};
