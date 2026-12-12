//! Bản sao `ref/fixtures/block_group_small.json` (const, không phụ thuộc serde).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenStep {
    pub hidden_checksum: u64,
    pub deltanet_checksums: [u64; 3],
    pub qsa_selected_len: u8,
    pub qsa_selected: [u32; 4],
}

impl GoldenStep {
    pub fn qsa_selected(&self) -> &[u32] {
        &self.qsa_selected[..self.qsa_selected_len as usize]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GoldenFixture {
    pub hidden: u32,
    pub vocab: u32,
    pub ngram_layer: u32,
    pub ngram_table_rows: u32,
    pub ngram_row_dim: u32,
    pub ngram_kernel: [f32; 3],
    pub ngram_branch_gates: [f32; 4],
    pub ngram_row_indices: [u32; 16],
    pub qsa_top_k: u32,
    pub qsa_capacity: u32,
    pub norm_weight: [f32; 4],
    pub mix_gates: [[f32; 4]; 4],
    pub scatter_gates: [[f32; 4]; 4],
    pub embed_table: [f32; 16],
    pub tokens: [u32; 2],
    pub steps: [GoldenStep; 2],
}

pub const GOLDEN: GoldenFixture = GoldenFixture {
    hidden: 4,
    vocab: 4,
    ngram_layer: 1,
    ngram_table_rows: 64,
    ngram_row_dim: 4,
    ngram_kernel: [0.25, 1.0, 0.25],
    ngram_branch_gates: [0.15, 0.15, 0.15, 0.15],
    ngram_row_indices: [52, 54, 58, 2, 18, 52, 54, 58, 2, 18, 52, 54, 58, 2, 18, 52],
    qsa_top_k: 2,
    qsa_capacity: 8,
    norm_weight: [1.0, 1.0, 1.0, 1.0],
    mix_gates: [
        [0.4, 0.2, 0.2, 0.2],
        [0.25, 0.25, 0.25, 0.25],
        [0.2, 0.3, 0.2, 0.3],
        [0.25, 0.25, 0.25, 0.25],
    ],
    scatter_gates: [
        [0.5, 0.1, 0.1, 0.3],
        [0.25, 0.25, 0.25, 0.25],
        [0.1, 0.2, 0.3, 0.4],
        [0.25, 0.25, 0.25, 0.25],
    ],
    embed_table: [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ],
    tokens: [1, 2],
    steps: [
        GoldenStep {
            hidden_checksum: 8_670_641_915_751_678_143,
            deltanet_checksums: [
                12_275_328_404_986_673_818,
                12_285_850_731_266_571_613,
                12_291_590_181_964_697_683,
            ],
            qsa_selected_len: 0,
            qsa_selected: [0; 4],
        },
        GoldenStep {
            hidden_checksum: 10_086_155_947_032_955_088,
            deltanet_checksums: [
                12_702_723_466_187_729_307,
                16_276_697_951_405_910_812,
                8_644_236_853_649_930_174,
            ],
            qsa_selected_len: 1,
            qsa_selected: [0, 0, 0, 0],
        },
    ],
};
