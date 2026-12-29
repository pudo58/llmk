//! Hai ô khách: nội dung mỗi lần chép phải tới sau kernel dùng nội dung cũ và trước kernel dùng nội dung mới.

use super::*;

#[test]
fn guest_cells_keep_every_layer_apart() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    const BYTES: usize = 5 << 20;
    const ROUNDS: usize = 9;
    dev.guest_open(BYTES).unwrap();
    assert_eq!(dev.guest_bytes(), 2 * BYTES);
    let layer = |i: usize| -> (Vec<u8>, Vec<u8>) {
        let fill = |seed: usize, n: usize| (0..n).map(move |b| (b * 31 + seed * 7 + b / 977) as u8);
        (fill(i, 3 << 20).collect(), fill(i + 100, 1 << 20).collect())
    };
    let layers: Vec<_> = (0..ROUNDS).map(layer).collect();
    let out = dev.alloc(ROUNDS * BYTES).unwrap();
    let load = |dev: &mut Device, i: usize| {
        let (a, b) = &layers[i];
        dev.guest_load(i % 2, &[(a, 0), (b, 4 << 20)]).unwrap();
    };
    load(&mut dev, 0);
    for i in 0..ROUNDS {
        dev.guest_enter(i % 2).unwrap();
        let at = out + (i * BYTES) as u64;
        // Vài lượt chép để ô còn bận khi lớp kế được nạp.
        for _ in 0..4 {
            dev.dtod(at, dev.guest_at(i % 2), BYTES).unwrap();
        }
        dev.guest_leave(i % 2).unwrap();
        if i + 1 < ROUNDS {
            load(&mut dev, i + 1);
        }
    }
    dev.stream_sync().unwrap();
    for (i, (a, b)) in layers.iter().enumerate() {
        let mut got = vec![0u8; BYTES];
        dev.dtoh_bytes(&mut got, out + (i * BYTES) as u64).unwrap();
        assert!(got[..a.len()] == a[..], "lớp {i}, phần đầu");
        assert!(got[4 << 20..][..b.len()] == b[..], "lớp {i}, phần sau");
    }
    assert!(dev.guest_load(0, &[(&layers[0].0, 4 << 20)]).is_err());
    // Trả VRAM rồi mở lại: vùng ghim cũ dùng tiếp, nội dung vẫn đúng.
    dev.batch_free().unwrap();
    assert_eq!((dev.guest_bytes(), dev.batch_bytes()), (0, 0));
    dev.guest_open(BYTES).unwrap();
    load(&mut dev, 1);
    dev.guest_enter(1).unwrap();
    dev.dtod(out, dev.guest_at(1), BYTES).unwrap();
    dev.stream_sync().unwrap();
    let mut got = vec![0u8; layers[1].0.len()];
    dev.dtoh_bytes(&mut got, out).unwrap();
    assert!(got == layers[1].0);
    dev.free_ptr(out);
    dev.guest_free();
    assert_eq!(dev.guest_bytes(), 0);
}
