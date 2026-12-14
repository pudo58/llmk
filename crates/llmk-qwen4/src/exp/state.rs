use super::config::ExpConfig;

pub struct ExpState {
    pub tokens: Vec<u32>,
    pub residual: Vec<f32>,
    pub linear_slot: Vec<Option<usize>>,
    pub attn_slot: Vec<Option<usize>>,
    /// Mỗi head một khối `d*d`, hàng `j` liền nhau: `s[j * d + i] = S[i][j]`.
    pub ssm_s: Vec<Vec<f32>>,
    pub ssm_conv: Vec<Vec<f32>>,
    pub k_cache: Vec<Vec<f32>>,
    pub v_cache: Vec<Vec<f32>>,
    pub idx_k: Vec<Vec<f32>>,
    /// Khoá indexer của từng khối nén đã đủ (trung bình, RMS, RoPE), `indexer_dim` mỗi khối.
    /// Chỉ phụ thuộc `idx_k` của khối và vị trí đầu khối nên tính một lần (trùng bit).
    pub idx_blk: Vec<Vec<f32>>,
    /// G2: cùng khoá khối xếp theo nhóm 8, thêm dần khi decode sparse.
    pub idx_lanes: Vec<Vec<f32>>,
    /// Bản sao K xếp làn cho attention CPU (L9): khối 8 vị trí, `[khối][kv][i][làn]`.
    pub k_lanes: Vec<Vec<f32>>,
    pub ple_hist: Vec<Vec<f32>>,
}

impl ExpState {
    pub fn new(cfg: &ExpConfig) -> Self {
        let mut linear_slot = vec![None; cfg.n_layers];
        let mut attn_slot = vec![None; cfg.n_layers];
        let mut ssm_s = Vec::new();
        let mut ssm_conv = Vec::new();
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        let mut idx_k = Vec::new();
        let mut idx_blk = Vec::new();
        let mut k_lanes = Vec::new();
        let qkv = cfg.qkv_dim();
        let hist = cfg.ssm_k.saturating_sub(1) * qkv;
        let s_len = cfg.n_v * cfg.ssm_d * cfg.ssm_d;
        for layer in 0..cfg.n_layers {
            if cfg.recurrent[layer] {
                linear_slot[layer] = Some(ssm_s.len());
                ssm_s.push(vec![0f32; s_len]);
                ssm_conv.push(vec![0f32; hist]);
            } else {
                attn_slot[layer] = Some(k_cache.len());
                k_cache.push(Vec::new());
                v_cache.push(Vec::new());
                idx_k.push(Vec::new());
                idx_blk.push(Vec::new());
                k_lanes.push(Vec::new());
            }
        }
        let ple_steps = cfg
            .ple
            .conv_k
            .saturating_sub(1)
            .saturating_mul(cfg.ple.ngram);
        let ple_hist = cfg
            .ple_layers
            .iter()
            .map(|_| vec![0f32; ple_steps * cfg.hc * cfg.hidden])
            .collect();
        Self {
            tokens: Vec::new(),
            residual: vec![0f32; cfg.hc * cfg.hidden],
            linear_slot,
            attn_slot,
            ssm_s,
            ssm_conv,
            k_cache,
            v_cache,
            idx_k,
            idx_lanes: vec![Vec::new(); idx_blk.len()],
            idx_blk,
            k_lanes,
            ple_hist,
        }
    }
}

/// D5: điểm phục hồi phía host của một chuỗi. Giữ độ dài các phần chỉ lớn dần theo token và
/// bản sao lịch sử PLE (nhỏ). Trạng thái DeltaNet nằm trên card và do runtime GPU lưu.
pub struct StateMark {
    tokens: usize,
    /// Mỗi slot attention: độ dài `k_cache`, `v_cache`, `idx_k`, `idx_blk`, `k_lanes`.
    attn: Vec<[usize; 5]>,
    ple_hist: Vec<Vec<f32>>,
}

/// Số vị trí mỗi khối của `k_lanes` (xem `attn::push_lanes`).
const LANES: usize = 8;

impl ExpState {
    pub fn mark(&self) -> StateMark {
        StateMark {
            tokens: self.tokens.len(),
            attn: (0..self.k_cache.len())
                .map(|s| {
                    [
                        self.k_cache[s].len(),
                        self.v_cache[s].len(),
                        self.idx_k[s].len(),
                        self.idx_blk[s].len(),
                        self.k_lanes[s].len(),
                    ]
                })
                .collect(),
            ple_hist: self.ple_hist.clone(),
        }
    }

    /// Bỏ mọi token nạp sau `mark`. `kv_dim` là số f32 của một hàng K.
    pub fn rewind(&mut self, mark: StateMark, kv_dim: usize) {
        self.tokens.truncate(mark.tokens);
        for (s, [k, v, idx_k, idx_blk, lanes]) in mark.attn.into_iter().enumerate() {
            self.k_cache[s].truncate(k);
            self.v_cache[s].truncate(v);
            self.idx_k[s].truncate(idx_k);
            self.idx_blk[s].truncate(idx_blk);
            // Nhóm 8 cuối có thể đã nhận khoá của token bị bỏ: dựng lại từ `idx_blk`.
            self.idx_lanes[s].clear();
            let rows = &mut self.k_lanes[s];
            rows.truncate(lanes);
            // Khối cuối còn làn của vị trí bị bỏ: đưa về 0 như lúc chưa ghi.
            let kept = k / kv_dim.max(1);
            let (blk, lane) = (kept / LANES, kept % LANES);
            let at = blk * kv_dim * LANES;
            if lane != 0 && rows.len() >= at + kv_dim * LANES {
                for cell in rows[at..at + kv_dim * LANES].as_chunks_mut::<LANES>().0 {
                    cell[lane..].fill(0.0);
                }
            }
        }
        self.ple_hist = mark.ple_hist;
    }
}
