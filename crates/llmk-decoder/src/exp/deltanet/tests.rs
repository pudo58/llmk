use super::*;

#[test]
fn state_update_matches_the_delta_rule() {
    let q = [1.0, 0.0];
    let k = [1.0, 0.0];
    let v = [0.0, 1.0];
    let mut s = vec![0f32; 4];
    let mut o = [0.0; 2];
    gdn(&q, &k, &v, 0.0, 1.0, &mut s, &mut o);
    let scale = 1.0 / 2.0f32.sqrt();
    assert!((o[0]).abs() < 1e-6);
    assert!((o[1] - scale).abs() < 1e-5);
    // S[i=0][j=1] = 1 nằm ở hàng j=1, cột i=0.
    assert!((s[2] - 1.0).abs() < 1e-6);
    let q2 = [0.0, 1.0];
    let k2 = [0.0, 1.0];
    let v2 = [1.0, 0.0];
    gdn(&q2, &k2, &v2, 0.0, 1.0, &mut s, &mut o);
    assert!((o[0] - scale).abs() < 1e-5);
    assert!(o[1].abs() < 1e-5);
}
