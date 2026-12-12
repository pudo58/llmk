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
            idx_blk,
            k_lanes,
            ple_hist,
        }
    }
}
