use super::*;

fn piece(dst: u64, src: usize, len: usize, region: Option<usize>) -> Piece {
    Piece {
        dst,
        src,
        len,
        region,
        first: false,
    }
}

#[test]
fn merge_joins_only_neighbours_in_one_region_up_to_the_limit() {
    let r = Some(1000);
    let pieces = [
        piece(0, 1000, 10, r),
        piece(10, 1010, 10, r),
        // Vượt 25 byte.
        piece(20, 1020, 10, r),
        // Đích không liền.
        piece(40, 1030, 5, r),
        // Nguồn liền nhưng khác vùng ghim.
        piece(45, 1035, 5, Some(1035)),
        piece(50, 1040, 5, None),
        piece(55, 1045, 5, None),
    ];
    let (jobs, of) = merge(&pieces, 25);
    let got: Vec<_> = jobs
        .iter()
        .map(|j| (j.dst, j.src, j.len, j.pinned))
        .collect();
    assert_eq!(
        got,
        [
            (0, 1000, 20, true),
            (20, 1020, 10, true),
            (40, 1030, 5, true),
            (45, 1035, 5, true),
            (50, 1040, 10, false),
        ]
    );
    assert_eq!(of, [0, 0, 1, 2, 3, 4, 4]);
    assert!(
        jobs.iter()
            .all(|j| j.track && j.mark == 0 && j.before == [0; 2])
    );
}

#[test]
fn merge_stops_where_a_new_allocation_starts() {
    let mut pieces = [0, 10, 20, 30].map(|at| piece(at, 1000 + at as usize, 10, None));
    pieces[2].first = true;
    let (jobs, of) = merge(&pieces, 100);
    let got: Vec<_> = jobs.iter().map(|j| (j.dst, j.len)).collect();
    assert_eq!(got, [(0, 20), (20, 20)]);
    assert_eq!(of, [0, 0, 1, 1]);
}

/// Trên card: hai vùng cấp phát sát nhau không được chép bằng một lệnh.
#[test]
fn pieces_know_where_an_allocation_starts() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let ptr = dev.alloc(4096).unwrap();
    assert!(dev.piece(ptr, &[0; 16]).first);
    assert!(!dev.piece(ptr + 16, &[0; 16]).first);
    dev.free_ptr(ptr);
}

/// Hai lớp nạp thẳng liên tiếp, đè lên nhau ở cùng ô: chờ lớp sau thì thấy byte của lớp sau.
#[test]
fn direct_layers_arrive_in_order_and_settle_waits_for_all() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    const LEN: usize = 1 << 20;
    let slots: Vec<u64> = (0..6).map(|_| dev.alloc(LEN).unwrap()).collect();
    let data: Vec<Vec<u8>> = (0..12u8).map(|i| vec![i + 1; LEN]).collect();
    for layer in 0..2 {
        let jobs: Vec<(u64, &[u8])> = (0..6)
            .map(|k| (slots[k], data[layer * 6 + k].as_slice()))
            .collect();
        dev.prewarm_kick(layer, &jobs).unwrap();
    }
    dev.prewarm_layer(7).unwrap();
    dev.prewarm_layer(1).unwrap();
    dev.prewarm_settle().unwrap();
    dev.wait_copies().unwrap();
    for (k, &slot) in slots.iter().enumerate() {
        let mut got = vec![0u8; LEN];
        dev.download_staged(slot, &mut got).unwrap();
        assert!(got.iter().all(|&b| b == 6 + k as u8 + 1), "ô {k}");
    }
    dev.copy_sync().unwrap();
    for slot in slots {
        dev.free_ptr(slot);
    }
}
