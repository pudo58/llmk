//! Kiểm thử chéo: mọi dtype dispatch cho cùng một bài toán nhỏ khi có thể.

use llmk_cpu::{ActMode, GemvDType, gemv_mode, gemv_q4_k, gemv_q8_0};

#[test]
fn q4k_512_cols_two_blocks_matches_double_block() {
    let mut block = vec![0u8; 144];
    block[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    for i in 0..4 {
        block[4 + i] = 1;
        block[12 + i] = 1;
    }
    block[16..144].fill(0x11);
    let weight = [block.clone(), block].concat();
    let x = vec![1f32; 512];
    let mut scalar = [0f32];
    let mut simd = [0f32];
    gemv_q4_k(&weight, 1, 512, &x, &mut scalar).unwrap();
    gemv_mode(
        GemvDType::Q4K,
        ActMode::F32,
        &weight,
        1,
        512,
        &x,
        &mut simd,
    )
    .unwrap();
    assert!((scalar[0] - 512.0).abs() < 0.2);
    assert!((simd[0] - scalar[0]).abs() < 0.2);
}

#[test]
fn q8_matches_dispatch() {
    let mut weight = vec![0u8; 34];
    weight[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    weight[2] = 1;
    let mut x = [0f32; 32];
    x[0] = 2.0;
    let mut y1 = [0f32];
    let mut y2 = [0f32];
    gemv_q8_0(&weight, 1, 32, &x, &mut y1).unwrap();
    gemv_mode(GemvDType::Q8_0, ActMode::F32, &weight, 1, 32, &x, &mut y2).unwrap();
    assert_eq!(y1, y2);
}