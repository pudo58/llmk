use super::config::ExpConfig;
use super::long::LongState;
use llmk_consts::decoder::exp::state::LANES;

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
    /// Chuỗi dài: K/V và khoá indexer nằm ở đây, sáu mảng tương ứng ở trên để trống.
    pub(crate) long: Option<LongState>,
    /// Số vị trí mỗi khối indexer.
    pub(super) compress: usize,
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
            long: None,
            compress: cfg.compress.iter().copied().max().unwrap_or(0).max(1) as usize,
        }
    }

    /// Khoá thô của các vị trí chưa đủ một khối, từng lớp.
    fn loose_keys(&self) -> Vec<Vec<f32>> {
        if let Some(long) = &self.long {
            return long.slots.iter().map(|slot| slot.raw.clone()).collect();
        }
        let len = self.tokens.len().max(1);
        let loose = self.tokens.len() % self.compress;
        self.idx_k
            .iter()
            .map(|keys| keys[keys.len() - keys.len() / len * loose..].to_vec())
            .collect()
    }
}

/// Mốc của một hàng. Các lớp chạy lần lượt nên ghi từng slot ngay khi xong hàng.
#[derive(Clone, Default)]
pub(super) struct StateMark {
    tokens: usize,
    attn: Vec<AttentionMark>,
    pub(super) ple_hist: Vec<Vec<f32>>,
    /// Để lùi khi chuỗi đã thành chuỗi dài từ lúc đặt mốc. Chỉ có ở mốc đặt giữa hai lượt.
    pub(super) loose: Vec<Vec<f32>>,
}

#[derive(Clone, Default)]
struct AttentionMark {
    lengths: [usize; 6],
    // pack_indexer có thể bổ sung khoá vào nhóm cuối dù độ dài chưa đổi.
    tail: Vec<f32>,
}

impl StateMark {
    /// Mốc của một chuỗi dài dựng lại từ đĩa.
    pub(super) fn long(tokens: usize, ple_hist: Vec<Vec<f32>>, loose: Vec<Vec<f32>>) -> Self {
        Self {
            tokens,
            attn: vec![AttentionMark::default(); loose.len()],
            ple_hist,
            loose,
        }
    }

    pub(super) fn tokens(&self) -> usize {
        self.tokens
    }

    pub(super) fn prepare(&mut self, state: &ExpState, accepted: usize) {
        self.tokens = state.tokens.len() + accepted;
        self.attn.resize_with(state.k_cache.len(), Default::default);
        self.ple_hist.resize_with(state.ple_hist.len(), Vec::new);
        if accepted == 0 {
            self.ple_hist.clone_from(&state.ple_hist);
            for slot in 0..self.attn.len() {
                self.attention(state, slot);
            }
        }
    }

    pub(super) fn attention(&mut self, state: &ExpState, s: usize) {
        let mark = &mut self.attn[s];
        let lanes = &state.idx_lanes[s];
        mark.lengths = [
            state.k_cache[s].len(),
            state.v_cache[s].len(),
            state.idx_k[s].len(),
            state.idx_blk[s].len(),
            state.k_lanes[s].len(),
            lanes.len(),
        ];
        mark.tail.clear();
        mark.tail
            .extend_from_slice(&lanes[lanes.len().saturating_sub(128 * LANES)..]);
    }

    /// Mốc K/V sau `len` vị trí, đặt sau khi cả lượt đã chạy: K/V và khoá thô chỉ nối thêm, khoá khối
    /// lấy từ `picks` (lớp không có trong đó giữ như trước lượt).
    pub(super) fn attention_rows(
        &mut self,
        state: &ExpState,
        picks: &super::attn::Picks,
        len: usize,
        cfg: &ExpConfig,
    ) {
        let kv = len * cfg.n_kv * cfg.head_dim;
        let t = len - state.tokens.len() - 1;
        for s in 0..self.attn.len() {
            self.attention(state, s);
            let mark = &mut self.attn[s];
            let has_key = state.idx_k[s].len() == state.tokens.len() * cfg.indexer_dim;
            let picked = picks.mark(s, t);
            let key = if has_key || picked.is_some() {
                len * cfg.indexer_dim
            } else {
                0
            };
            let lanes = len.div_ceil(LANES) * LANES * cfg.n_kv * cfg.head_dim;
            let [.., blocks, _, packed] = mark.lengths;
            let (blocks, packed) = picked.map_or((blocks, packed), |p| (p.0, p.1));
            mark.lengths = [kv, kv, key, blocks, lanes, packed];
            if let Some(p) = picked {
                mark.tail.clone_from(&p.2);
            }
        }
    }

    pub(super) fn kv_lengths(&self, kv_dim: usize, out: &mut Vec<usize>) {
        out.clear();
        out.extend(self.attn.iter().map(|m| m.lengths[0] / kv_dim.max(1)));
    }
}

impl ExpState {
    pub(super) fn mark(&self) -> StateMark {
        let mut mark = StateMark::default();
        mark.prepare(self, 0);
        mark.loose = self.loose_keys();
        mark
    }

    /// Bản sao của phần tới `mark`. DeltaNet để trống: bên gọi lấy từ bản lưu của mốc.
    pub(super) fn prefix(&self, mark: &StateMark, cfg: &ExpConfig) -> Self {
        let mut out = Self::new(cfg);
        let head = |v: &Vec<f32>, n: usize| v[..n.min(v.len())].to_vec();
        out.tokens = self.tokens[..mark.tokens].to_vec();
        if let Some(long) = &self.long {
            let mut long = long.clone();
            long.pools.iter_mut().for_each(|pool| pool.clear());
            out.long = Some(long);
        }
        for (s, m) in mark.attn.iter().enumerate() {
            let [k, v, idx_k, idx_blk, lanes, packed] = m.lengths;
            out.k_cache[s] = head(&self.k_cache[s], k);
            out.v_cache[s] = head(&self.v_cache[s], v);
            out.idx_k[s] = head(&self.idx_k[s], idx_k);
            out.idx_blk[s] = head(&self.idx_blk[s], idx_blk);
            out.k_lanes[s] = head(&self.k_lanes[s], lanes);
            out.idx_lanes[s] = head(&self.idx_lanes[s], packed);
        }
        out.rewind(mark, cfg.n_kv * cfg.head_dim);
        out
    }

    /// RAM của K/V và các khoá dẫn xuất.
    pub(super) fn bytes(&self) -> usize {
        let long = self.long.as_ref().map_or(0, LongState::bytes);
        let short: usize = [
            &self.k_cache,
            &self.v_cache,
            &self.idx_k,
            &self.idx_blk,
            &self.idx_lanes,
            &self.k_lanes,
        ]
        .into_iter()
        .flatten()
        .map(|v| v.capacity() * 4)
        .sum();
        short + long
    }

    /// Bỏ đuôi chưa nhận. K/V và khoá khối chỉ nối thêm, làn K cuối phải xoá đuôi.
    pub(super) fn rewind(&mut self, mark: &StateMark, kv_dim: usize) {
        self.tokens.truncate(mark.tokens);
        self.ple_hist.clone_from(&mark.ple_hist);
        if let Some(long) = &mut self.long {
            return long.truncate(mark.tokens, &mark.loose, self.compress);
        }
        for (s, m) in mark.attn.iter().enumerate() {
            let [k, v, idx_k, idx_blk, lanes, packed] = m.lengths;
            self.k_cache[s].truncate(k);
            self.v_cache[s].truncate(v);
            self.idx_k[s].truncate(idx_k);
            self.idx_blk[s].truncate(idx_blk);
            let keys = &mut self.idx_lanes[s];
            let start = packed - m.tail.len();
            if keys.len() >= start {
                keys.truncate(start);
                keys.extend_from_slice(&m.tail);
            } else {
                // Attention đã huỷ cache dẫn xuất khi lùi về CPU.
                keys.clear();
            }
            let rows = &mut self.k_lanes[s];
            rows.truncate(lanes);
            let kept = k / kv_dim.max(1);
            let (blk, lane) = (kept / LANES, kept % LANES);
            let at = blk * kv_dim * LANES;
            if lane != 0 && rows.len() >= at + kv_dim * LANES {
                for cell in rows[at..at + kv_dim * LANES].as_chunks_mut::<LANES>().0 {
                    cell[lane..].fill(0.0);
                }
            }
        }
    }
}
