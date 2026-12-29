use super::*;

/// Dạng số nguyên của trọng số và đầu vào nằm gọn trong chỗ của hai nửa FP16.
#[test]
fn integer_form_fits_the_fp16_layout() {
    for m in 1..=HC_BATCH_TILE {
        let lay = hc_mma_layout(4096, m, (4, 8192, 256), (DevKind::Q4, DevKind::Q4)).unwrap();
        let room = lay.off_part - lay.off_x16;
        assert!(hc_int_tmp(m, 8192, lay.down_splits) <= room && hc_int_tmp(m, 256, 1) <= room);
        assert!(8192 * 256 / 4 <= lay.off_w_down - lay.off_w_up_lo);
    }
}

#[test]
fn hc_mma_layout_sizes_and_rejects_bad_shapes() {
    let base = 17_307_648usize;
    let l5 = hc_mma_layout(base, 256, (4, 8192, 256), (DevKind::Q6, DevKind::Q4)).unwrap();
    assert_eq!(l5.down_splits, HC_DOWN_SPLITK);
    assert_eq!(l5.off_w_up, base);
    assert_eq!(l5.off_w_up_lo, base + 8192 * 256 * 2);
    assert_eq!(l5.off_w_down, l5.off_w_up_lo + 8192 * 256 * 2);
    assert_eq!(l5.off_w_down_lo, l5.off_w_down + 256 * 8192 * 2);
    assert_eq!(l5.off_x16, l5.off_w_down_lo + 256 * 8192 * 2);
    assert_eq!(l5.off_x16_lo, l5.off_x16 + 256 * 8192 * 2);
    assert_eq!(l5.off_part, l5.off_x16_lo + 256 * 8192 * 2);
    assert_eq!(l5.total, l5.off_part + HC_DOWN_SPLITK * 256 * 256 * 4);

    // Tail chunk < 64 still pads x16 up to 64 rows for mma_proj.
    let small = hc_mma_layout(4096, 5, (4, 8192, 256), (DevKind::Q4, DevKind::Q4)).unwrap();
    assert_eq!(small.off_x16_lo - small.off_x16, 64 * 8192 * 2);
    let small5 = hc_mma_layout(4096, 5, (4, 512, 256), (DevKind::Q4, DevKind::Q4)).unwrap();
    assert_eq!(small5.down_splits, 1);
    assert_eq!(small5.off_part, 0);
    assert_eq!(small5.total - small5.off_x16, 2 * 64 * 512 * 2);

    // Unsupported shapes fall back to None.
    assert_eq!(
        hc_mma_layout(base, 256, (4, 8192, 128), (DevKind::Q4, DevKind::Q4)),
        None
    );
    // `width` chia hết 64 nhưng không chia hết 256.
    assert_eq!(
        hc_mma_layout(base, 256, (4, 8256, 256), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_mma_layout(base, 256, (4, 8192, 256), (DevKind::F16, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_mma_layout(base, 256, (4, 128, 256), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_mma_layout(base, 256, (4, 8192, 256), (DevKind::Q4, DevKind::F16)),
        None
    );
}
