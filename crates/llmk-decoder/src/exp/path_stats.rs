//! Đếm đường chạy thực của khối mỗi lớp trong prefill theo lô, in khi `LLMK_PLAN` lúc model
//! đóng. Đơn vị là token × lớp; chỉ cộng khi khối của lớp chạy xong. Không đồng bộ card,
//! không đổi phép tính.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Đường khối của một lớp cho cả lô.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockPath {
    /// DeltaNet dense trọn lô ngay ở lượt 1 (`delta_dense` và combine xong).
    DeltaBatch,
    /// DeltaNet hai lượt: lượt 1 chuẩn bị cả lô (`ba`, có thể GEMM QKV), phần tuần tự lặp từng
    /// token trên card; proj và combine có thể theo lô.
    DeltaTwoPass,
    /// Attention trọn lô.
    AttnBatch,
    /// Khối lặp từng token (HC hoặc indexer có thể đã gom lô; lõi có thể chạy trên host).
    Token,
}

impl BlockPath {
    fn slot(self) -> usize {
        match self {
            Self::DeltaBatch => 0,
            Self::DeltaTwoPass => 1,
            Self::AttnBatch => 2,
            Self::Token => 3,
        }
    }
}

pub(crate) struct PathStats {
    on: bool,
    layers: Vec<[AtomicU64; 4]>,
    /// Token của các lô prefill mà đường lô từ chối ngay đầu, caller chạy từng token.
    fallback: AtomicU64,
}

impl PathStats {
    pub(crate) fn new(layers: usize, on: bool) -> Self {
        Self {
            on,
            layers: (0..if on { layers } else { 0 })
                .map(|_| std::array::from_fn(|_| AtomicU64::new(0)))
                .collect(),
            fallback: AtomicU64::new(0),
        }
    }

    /// `n` token của lớp `layer` đi đường `path`.
    pub(crate) fn block(&self, layer: usize, path: BlockPath, n: usize) {
        if let Some(row) = self.layers.get(layer) {
            row[path.slot()].fetch_add(n as u64, Relaxed);
        }
    }

    /// `n` token prefill bị trả về chạy từng token.
    pub(crate) fn fallback(&self, n: usize) {
        if self.on {
            self.fallback.fetch_add(n as u64, Relaxed);
        }
    }

    /// Các dòng `LLMK_PLAN path`, một dòng mỗi lớp có token, rồi dòng tổng.
    pub(crate) fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut sum = [0u64; 4];
        for (i, row) in self.layers.iter().enumerate() {
            let v: [u64; 4] = std::array::from_fn(|k| row[k].load(Relaxed));
            if v.iter().all(|&x| x == 0) {
                continue;
            }
            for k in 0..4 {
                sum[k] += v[k];
            }
            out.push(format!(
                "LLMK_PLAN path layer={i} delta_batch={} delta_2pass={} attn_batch={} token={}",
                v[0], v[1], v[2], v[3]
            ));
        }
        out.push(format!(
            "LLMK_PLAN path total delta_batch={} delta_2pass={} attn_batch={} token={} prefill_fallback={}",
            sum[0],
            sum[1],
            sum[2],
            sum[3],
            self.fallback.load(Relaxed)
        ));
        out
    }
}

impl Drop for PathStats {
    fn drop(&mut self) {
        if self.on {
            for line in self.lines() {
                eprintln!("{line}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_per_layer_and_total() {
        let s = PathStats::new(3, true);
        s.block(0, BlockPath::DeltaBatch, 5);
        s.block(2, BlockPath::Token, 2);
        s.block(2, BlockPath::AttnBatch, 3);
        s.block(9, BlockPath::Token, 7);
        s.fallback(4);
        let lines = s.lines();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].ends_with("layer=0 delta_batch=5 delta_2pass=0 attn_batch=0 token=0"));
        assert!(lines[1].ends_with("layer=2 delta_batch=0 delta_2pass=0 attn_batch=3 token=2"));
        assert!(lines[2].ends_with("token=2 prefill_fallback=4"));
        std::mem::forget(s);
    }

    #[test]
    fn off_counts_nothing() {
        let s = PathStats::new(3, false);
        s.block(0, BlockPath::Token, 5);
        s.fallback(4);
        assert_eq!(
            s.lines(),
            vec![
                "LLMK_PLAN path total delta_batch=0 delta_2pass=0 attn_batch=0 token=0 prefill_fallback=0"
            ]
        );
    }
}
