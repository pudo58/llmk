//! Khớp fixture `ref/fixtures/block_group_small.json` (teacher-forced, mốc 6e).

use llmk_core::{GgmlType, Session, TensorOut, write_gguf};
use llmk_decoder::{
    BlockGroupParams, BlockGroupState, BlockGroupTrace, DeltaNetParams, QsaParams,
    block_group_step, gather_embedding_f32, ngram_row_indices,
};
use std::path::Path;

mod golden_fixture;
use golden_fixture::GOLDEN;

fn f32_mat_diag(h: usize, scale: f32) -> Vec<f32> {
    let mut m = vec![0f32; h * h];
    for i in 0..h {
        m[i * h + i] = scale;
    }
    m
}

fn golden_params<'a>(_mats: &'a [Vec<f32>; 4], dn: &'a DeltaNetParams<'a>) -> BlockGroupParams<'a> {
    let h = GOLDEN.hidden as usize;
    BlockGroupParams {
        hidden: h,
        ngram_layer: GOLDEN.ngram_layer as usize,
        ngram_table_rows: GOLDEN.ngram_table_rows,
        ngram_row_dim: GOLDEN.ngram_row_dim as usize,
        ngram_kernel: GOLDEN.ngram_kernel,
        ngram_branch_gates: GOLDEN.ngram_branch_gates,
        mix_gates: &GOLDEN.mix_gates,
        scatter_gates: &GOLDEN.scatter_gates,
        deltanet: dn,
        qsa: QsaParams {
            top_k: GOLDEN.qsa_top_k as usize,
            hidden: h,
        },
        qsa_capacity: GOLDEN.qsa_capacity as usize,
        moe: None,
    }
}

fn deltanet_for_mats(mats: &[Vec<f32>; 4]) -> DeltaNetParams<'_> {
    let h = GOLDEN.hidden as usize;
    DeltaNetParams {
        w_z: &mats[0],
        w_s: &mats[1],
        w_u: &mats[2],
        w_o: &mats[3],
        norm_weight: &GOLDEN.norm_weight,
        hidden: h,
    }
}

fn write_ngram_gguf(path: &Path) {
    let h = GOLDEN.hidden as usize;
    let rows = GOLDEN.ngram_table_rows as usize;
    let row_bytes = h * 4;
    let mut data = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        let v = (r as f32 * 0.01).to_le_bytes();
        for i in 0..h {
            data[r * row_bytes + i * 4..r * row_bytes + i * 4 + 4].copy_from_slice(&v);
        }
    }
    let emb: Vec<u8> = GOLDEN
        .embed_table
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let tensors = vec![
        TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![h as u64, (GOLDEN.vocab as u64)],
            ty: GgmlType::F32,
            data: emb,
        },
        TensorOut {
            name: "blk.1.per_layer_token_embd.weight".into(),
            dims: vec![h as u64, rows as u64],
            ty: GgmlType::F32,
            data,
        },
        TensorOut {
            name: "output.weight".into(),
            dims: vec![h as u64],
            ty: GgmlType::F32,
            data: vec![0u8; h * 4],
        },
    ];
    let bytes = write_gguf(&[], &tensors).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn run_trace(session: &mut Session, params: &BlockGroupParams<'_>) -> Vec<BlockGroupTrace> {
    let h = params.hidden;
    let mut state = BlockGroupState::new(h, params.qsa_capacity);
    let mut traces = Vec::new();
    let mut logits = vec![0f32; 4];
    let mut scratch = vec![0f32; h];
    let mut embed = vec![0f32; h];
    for &token in GOLDEN.tokens.iter() {
        gather_embedding_f32(session, "token_embd.weight", token, h, &mut embed).unwrap();
        let trace = block_group_step(
            params,
            &mut state,
            Some(session),
            Some("blk.1.per_layer_token_embd.weight"),
            token,
            &embed,
            &mut logits,
            &mut scratch,
            true,
            None,
        )
        .unwrap();
        traces.push(trace);
    }
    traces
}

#[test]
fn block_group_matches_golden_fixture() {
    let path = std::env::temp_dir().join(format!("llmk-bg-golden-{}.gguf", std::process::id()));
    write_ngram_gguf(&path);
    let mut session = Session::open(&path, 256 * 1024, 0).unwrap();

    let h = GOLDEN.hidden as usize;
    let mats = [
        f32_mat_diag(h, 0.2),
        f32_mat_diag(h, 0.5),
        f32_mat_diag(h, 0.3),
        f32_mat_diag(h, 1.0),
    ];
    let dn = deltanet_for_mats(&mats);
    let params = golden_params(&mats, &dn);
    let traces = run_trace(&mut session, &params);
    let _ = std::fs::remove_file(&path);

    assert_eq!(traces.len(), GOLDEN.steps.len());
    for (got, want) in traces.iter().zip(GOLDEN.steps.iter()) {
        // `tanh` và `exp` của DeltaNet lấy từ thư viện toán của hệ điều hành, khác nhau ở bit cuối giữa các
        // hệ, và độ lệch đó đi tiếp vào hidden của các bước sau. Mã chuẩn ghi trên Windows nên chỉ so từng bit
        // ở đó. Hệ khác vẫn chạy đủ các bước và kiểm lựa chọn QSA.
        if cfg!(windows) {
            assert_eq!(got.hidden_checksum, want.hidden_checksum);
            assert_eq!(got.deltanet_checksums, want.deltanet_checksums);
        }
        assert_eq!(got.qsa_selected.as_slice(), want.qsa_selected());
    }
}

#[test]
#[ignore = "chạy thủ công để in checksum cập nhật golden_fixture.rs / ref/fixtures/block_group_small.json"]
fn record_golden_checksums() {
    let path = std::env::temp_dir().join(format!("llmk-bg-record-{}.gguf", std::process::id()));
    write_ngram_gguf(&path);
    let mut session = Session::open(&path, 256 * 1024, 0).unwrap();
    let h = GOLDEN.hidden as usize;
    let mats = [
        f32_mat_diag(h, 0.2),
        f32_mat_diag(h, 0.5),
        f32_mat_diag(h, 0.3),
        f32_mat_diag(h, 1.0),
    ];
    let dn = deltanet_for_mats(&mats);
    let params = golden_params(&mats, &dn);
    let traces = run_trace(&mut session, &params);
    let _ = std::fs::remove_file(&path);
    for (i, t) in traces.iter().enumerate() {
        eprintln!("step {i} hidden_checksum={}", t.hidden_checksum);
        eprintln!("  deltanet_checksums={:?}", t.deltanet_checksums);
        eprintln!("  qsa_selected={:?}", t.qsa_selected);
    }
    let idx = ngram_row_indices(
        GOLDEN.tokens[1],
        GOLDEN.tokens[0],
        0,
        GOLDEN.ngram_table_rows,
    );
    eprintln!("ngram_row_indices step1={idx:?}");
}

#[test]
fn golden_ngram_indices_documented_in_fixture() {
    let mut prev = [0u32; 2];
    for (step, &token) in GOLDEN.tokens.iter().enumerate() {
        if step == GOLDEN.ngram_layer as usize {
            let idx = ngram_row_indices(token, prev[0], prev[1], GOLDEN.ngram_table_rows);
            assert_eq!(idx, GOLDEN.ngram_row_indices, "step {step}");
        }
        prev[1] = prev[0];
        prev[0] = token;
    }
}
