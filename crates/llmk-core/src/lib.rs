//! Index GGUF, ngân sách RAM và cache expert của runtime `llmk`.
//!
//! Bảng n-gram không được nạp cả khối. Expert nạp hết khi còn RAM, hết chỗ thì LRU.

mod cache;
mod gguf;
mod hot_pool;
mod io;
mod map;
mod plan;
mod probe;
mod session;
mod spec;
mod transfer;

pub use cache::{
    CacheError, CacheStats, ExpertCache, ExpertKey, GivePlan, Given, RandomRead, RowCache, RowKey,
    gather_rows_cached, sum_in_id_order,
};
pub use gguf::{
    GgmlType, GgufError, GgufIndex, MetaValue, OutValue, TensorClass, TensorInfo, TensorOut,
    block_layer, classify, open, open_with_strings, write_gguf,
};
pub use hot_pool::{HotPool, ResidentId};
pub use io::{FileReader, LoadWatch};
pub use plan::{
    AutoRam, Bandwidths, Decision, ExpertMode, ExpertUnit, FilePlan, HierarchyTransfer, Machine,
    MemoryNeed, PinLayout, PlanError, PlanTokenEstimate, PreloadRank, RamNeed, RoutedLoad,
    SpareSplit, TokenTraffic, bandwidth_bound, bandwidths_from_probe, blocks_to_guarantee,
    compare_slot_to_ngram, decide, expert_ram_matching_preload, feasible_misses,
    feasible_misses_hierarchy, feasible_misses_sequential, finishes_within, gathered_bytes,
    guaranteed_blocks, hierarchy_lower_nanos, hierarchy_overlap_gain_nanos,
    hierarchy_sequential_nanos, hierarchy_transfer, hits_to_beat_ngram, misses_matching_preload,
    moe_expert_bytes, one_reader_covers, optimal_spare_split, parse_bytes, pick_ram,
    pinned_traffic, plan_file, plan_token_estimate, preload_rank, quant_speed_ratio,
    ram_bytes_to_hide, ssd_fully_hidden, support_bytes, token_nanos, token_traffic,
    wasted_prefetch_bytes, worst_case_read_bytes,
};
pub use probe::{
    CpuFeatures, DiskRates, MemoryStatus, ProbeConfig, ProbeReport, cpu_features, disk_probe,
    disk_probe_file, memory_status, probe_model, probe_report, probe_with, ram_read_bytes_per_sec,
    ram_read_mt,
};
pub use probe::{VramDemand, VramRivals, disk_free, process_name};
pub use session::{
    ExpertCatalog, ExpertLoad, ExpertStream, GatherPlan, ReadEarly, RowAhead, RowWait, Session,
    SessionError, SessionPlan, ShareRam, expert_parts,
};
pub use spec::{Arch, ModelSpec};
pub use transfer::gather_rows;
