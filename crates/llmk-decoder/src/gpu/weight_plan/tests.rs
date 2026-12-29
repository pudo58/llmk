use super::*;
use llmk_core::{OutValue, TensorOut, open, write_gguf};

fn mat(name: &str, ty: GgmlType, cols: u64, rows: u64) -> TensorOut {
    let (elems, bytes) = ty.block();
    let n = (cols * rows / elems * bytes) as usize;
    TensorOut {
        name: name.into(),
        dims: vec![cols, rows],
        ty,
        data: vec![0; n],
    }
}

fn plan(tag: &str, tensors: Vec<TensorOut>) -> Vec<MatSpec> {
    let meta = vec![("llama.block_count".into(), OutValue::U32(1))];
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-wplan-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let index = open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    resident_mats(&index).unwrap()
}

#[test]
fn same_type_and_width_join_into_one_matrix() {
    let mats = plan(
        "join",
        vec![
            mat("blk.0.attn_qkv.weight", GgmlType::Q8_0, 256, 6),
            mat("blk.0.attn_gate.weight", GgmlType::Q8_0, 256, 2),
            mat("blk.0.ssm_out.weight", GgmlType::Q4K, 256, 4),
        ],
    );
    assert_eq!(mats.len(), 2);
    let qkv = &mats[0];
    assert_eq!(qkv.then.as_deref(), Some("blk.0.attn_gate.weight"));
    assert_eq!((qkv.rows, qkv.cols), (8, 256));
    assert_eq!(qkv.src_bytes, 8 * 8 * 34);
    // Q8_0 giữ nguyên byte trên card.
    assert_eq!((qkv.form, qkv.bytes), (DevForm::Q8, 8 * 8 * 34));
    let out = &mats[1];
    assert_eq!((out.form, out.bytes), (DevForm::Q4, 4 * 144));
}

#[test]
fn different_types_stay_apart() {
    let mats = plan(
        "apart",
        vec![
            mat("blk.0.ssm_beta.weight", GgmlType::Q8_0, 64, 2),
            mat("blk.0.ssm_alpha.weight", GgmlType::F32, 64, 2),
        ],
    );
    assert_eq!(mats.len(), 2);
    assert!(mats.iter().all(|m| m.then.is_none()));
    assert_eq!((mats[1].form, mats[1].bytes), (DevForm::F32, 64 * 2 * 4));
}

#[test]
fn join_waits_for_a_block_boundary() {
    // 1 × 32 phần tử Q8_0 là đúng một khối; nối được. Q4_K cần 256 phần tử mỗi khối.
    let mats = plan(
        "blocks",
        vec![
            mat("blk.0.ssm_beta.weight", GgmlType::Q8_0, 32, 1),
            mat("blk.0.ssm_alpha.weight", GgmlType::Q8_0, 32, 1),
        ],
    );
    assert_eq!(mats.len(), 1);
    assert!(!whole_blocks(GgmlType::Q4K, 1, 128));
    assert!(whole_blocks(GgmlType::Q4K, 2, 128));
}

#[test]
fn quant_with_odd_byte_count_is_refused_at_plan_time() {
    assert_eq!(form_of(GgmlType::Q6K, 1, 256, 210), Ok((DevForm::Q6, 210)));
    assert!(form_of(GgmlType::Q6K, 1, 256, 200).is_err());
    assert!(form_of(GgmlType::Q4K, 1, 128, 72).is_err());
    assert_eq!(form_of(GgmlType::Q8_0, 1, 64, 68), Ok((DevForm::Q8, 68)));
    assert!(form_of(GgmlType::Q8_0, 1, 64, 66).is_err());
}

/// q, k, v và gate, up nằm liền nhau khi cùng dạng và cùng số cột; ma trận khác dạng cắt đoạn.
#[test]
fn matrices_that_read_the_same_vector_sit_side_by_side() {
    use GgmlType::{Q4K, Q6K};
    let mats = plan(
        "side",
        vec![
            mat("blk.0.attn_k.weight", Q4K, 256, 2),
            mat("blk.0.attn_output.weight", Q4K, 256, 4),
            mat("blk.0.attn_q.weight", Q4K, 256, 4),
            mat("blk.0.attn_v.weight", Q6K, 256, 2),
            mat("blk.0.ffn_down.weight", Q4K, 512, 4),
            mat("blk.0.ffn_gate.weight", Q6K, 256, 6),
            mat("blk.0.ffn_up.weight", Q6K, 256, 6),
        ],
    );
    let (q4, q6) = (144, 210);
    let q = Some((2, 0, 6 * q4));
    let k = Some((2, 4 * q4, 6 * q4));
    let (gate, up) = (Some((5, 0, 12 * q6)), Some((5, 6 * q6, 12 * q6)));
    let want = vec![k, None, q, None, None, gate, up];
    assert_eq!(places(&mats), want);
}
