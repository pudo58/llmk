//! Cờ lô của `ExecutionPlan`: hàm thuần trên hình dạng router và các công tắc môi trường, để
//! test được không qua `OnceLock`.

/// Công tắc môi trường liên quan tới lô, đọc một lần lúc nạp model.
#[derive(Clone, Copy, Debug)]
pub(in crate::exp) struct Toggles {
    pub gpu_route: bool,
    pub hc_batch: bool,
    pub hc_mma: Option<u8>,
    pub idx_batch: bool,
    pub dense_gemm: bool,
    pub deltanet: bool,
    pub route_batch: bool,
    pub comb_batch: bool,
}

impl Toggles {
    pub(in crate::exp) fn read() -> Self {
        Self {
            gpu_route: super::ffn::gpu_route_on(),
            hc_batch: llmk_env::GPU_HC_BATCH.on(),
            hc_mma: llmk_env::GPU_HC_MMA.parse::<u8>(),
            idx_batch: llmk_env::GPU_IDX_BATCH.on(),
            dense_gemm: llmk_env::GPU_DENSE_GEMM.on(),
            deltanet: super::deltanet::chunk_on(),
            route_batch: super::ffn::route_batch_on(),
            comb_batch: super::ffn::comb_batch_on(),
        }
    }
}

/// Lịch prefill theo lô. `Fixed`: router 256/8 trên card (A2, many, M3). `HostToken`: router
/// khác 256/8, attention/DeltaNet/HC vẫn theo lô, FFN mỗi token qua đường decode (`step_dev`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prefill {
    Off,
    Fixed,
    HostToken,
    /// Như `HostToken` nhưng chiếu router cả lô một lần trên card, chọn trên CPU, rồi đi đường
    /// expert trượt theo lô. Lớp nào card không nhận thì lớp đó về `HostToken`.
    HostRows,
}

/// Kết quả: mỗi phép theo lô một cờ riêng.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::exp) struct BatchFlags {
    pub gpu_route: bool,
    pub prefill: Prefill,
    pub verify_chunk: bool,
    pub hc_batch: bool,
    pub hc_mma: u8,
    pub idx_batch: bool,
    pub ple_batch: bool,
    pub delta_batch: bool,
    pub route_batch: bool,
    pub combine_batch: bool,
}

/// `shape8`: router đúng 256 expert chọn 8 theo luật `softmax_norm`, thứ duy nhất kernel router
/// trên card nhận. Với 256/8, `LLMK_GPU_ROUTE=0` tắt cả lô như trước; model khác hình dạng
/// chạy lịch `HostToken`, các phép không phụ thuộc router giữ cờ riêng.
pub(in crate::exp) fn batch_flags(gpu: bool, shape8: bool, t: Toggles) -> BatchFlags {
    let gpu_route = gpu && shape8 && t.gpu_route;
    let open = gpu && (!shape8 || t.gpu_route);
    let hc_batch = open && t.hc_batch;
    BatchFlags {
        gpu_route,
        prefill: if gpu_route {
            Prefill::Fixed
        } else if open && hc_batch && t.route_batch {
            Prefill::HostRows
        } else if open {
            Prefill::HostToken
        } else {
            Prefill::Off
        },
        verify_chunk: gpu_route,
        hc_batch,
        // Không có HC theo lô thì không có đường MMA nào để chọn.
        hc_mma: if hc_batch {
            super::hc_mma_mode_from(t.hc_mma)
        } else {
            0
        },
        idx_batch: hc_batch && t.idx_batch,
        ple_batch: open && t.dense_gemm,
        delta_batch: open && t.deltanet,
        route_batch: gpu_route && hc_batch && t.route_batch,
        combine_batch: open && t.comb_batch,
    }
}

#[cfg(test)]
mod tests;
