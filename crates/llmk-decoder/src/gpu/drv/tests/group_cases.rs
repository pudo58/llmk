//! Nhóm expert theo lô so với `mma_layer`.

use super::*;

/// Một bước của kịch bản nhóm: nhóm expert (đường R11) hoặc một expert đường cũ.
enum GroupStep {
    Group(Vec<usize>),
    Legacy(usize),
}

/// R11: nhóm expert nóng (`moe_group_begin`/`moe_group_run`) trùng từng bit với `mma_layer` từng
/// expert theo cùng thứ tự: trọng số Q4_K/Q6_K trộn, token trùng giữa các expert, `out` ban đầu
/// khác 0 (như phần nguội đã cộng trước). Thêm theo review vòng 10 của astra: nhóm vừa đúng 640
/// hàng, nhóm phải tách vì quá 640, metadata có khoảng trống (`hold_expert` trả `None`), đường cũ
/// xen giữa hai nhóm, thứ tự đảo, và các lần gọi sai bị từ chối trước khi xếp lệnh.
#[test]
fn moe_group_matches_mma_layer_bitwise() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let (hidden, inter, n) = (2048usize, 512usize, 700usize);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Khối Q4_K 144 byte / Q6_K 210 byte, thang f16 cố định để không ra NaN hay tràn f16.
    let blob = |q6: bool, next: &mut dyn FnMut() -> u64| -> Vec<u8> {
        let (size, blocks) = (if q6 { 210 } else { 144 }, hidden * inter / 256);
        let mut b: Vec<u8> = (0..size * blocks).map(|_| next() as u8).collect();
        for k in 0..blocks {
            let at = k * size;
            if q6 {
                b[at + 208..at + 210].copy_from_slice(&0x1000u16.to_le_bytes());
            } else {
                b[at..at + 2].copy_from_slice(&0x1000u16.to_le_bytes());
                b[at + 2..at + 4].copy_from_slice(&0x0c00u16.to_le_bytes());
            }
        }
        b
    };
    let kinds = [
        [false, false, true],
        [true, false, false],
        [false, true, false],
        [true, true, true],
        [false, false, false],
        [false, true, true],
    ];
    // Số token của từng expert. 1 + 17 + 607 padded = 656 (phải tách); 16 + 17 + 592 = 640 (vừa
    // đủ); 641 chỉ chạy được đường cũ.
    let sizes = [40usize, 1, 17, 607, 16, 592, 641, 33, 100];
    let mut mats = Vec::new();
    let mut lists: Vec<Vec<u32>> = Vec::new();
    let mut wts: Vec<Vec<f32>> = Vec::new();
    for (e, &m) in sizes.iter().enumerate() {
        let mut three = [DevMat {
            ptr: 0,
            rows: 0,
            cols: 0,
            kind: DevKind::Q4,
        }; 3];
        for (i, q6) in kinds[e % kinds.len()].into_iter().enumerate() {
            let bytes = blob(q6, &mut next);
            let ptr = dev.alloc(bytes.len()).unwrap();
            dev.upload(ptr, &bytes).unwrap();
            let (rows, cols) = if i == 2 {
                (hidden, inter)
            } else {
                (inter, hidden)
            };
            three[i] = DevMat {
                ptr,
                rows,
                cols,
                kind: if q6 { DevKind::Q6 } else { DevKind::Q4 },
            };
        }
        mats.push(three);
        // `m` token khác nhau, tăng dần; các expert chọn ngẫu nhiên nên token trùng nhau nhiều.
        let mut order: Vec<(u64, u32)> = (0..n as u32).map(|t| (next(), t)).collect();
        order.sort_unstable();
        let mut list: Vec<u32> = order[..m].iter().map(|&(_, t)| t).collect();
        list.sort_unstable();
        wts.push(
            list.iter()
                .map(|&t| 0.125 + ((t as usize * 7 + e) % 13) as f32 / 32.0)
                .collect(),
        );
        lists.push(list);
    }
    let x: Vec<f32> = (0..n * hidden)
        .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5)
        .collect();
    let out0: Vec<f32> = (0..n * hidden)
        .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0)
        .collect();
    let xd = dev.alloc(n * hidden * 4).unwrap();
    dev.upload(xd, f32_bytes(&x)).unwrap();
    let oa = dev.alloc(n * hidden * 4).unwrap();
    let ob = dev.alloc(n * hidden * 4).unwrap();
    dev.reserve_batch_tmp(17 << 20).unwrap();
    let mut ids = Vec::new();
    let mut ws = Vec::new();
    let mut at = Vec::new();
    for (l, w) in lists.iter().zip(&wts) {
        at.push(ids.len());
        ids.extend_from_slice(l);
        ws.extend_from_slice(w);
    }
    let job = |e: usize| GroupJob {
        mats: mats[e],
        at: at[e],
        m: lists[e].len(),
    };
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();

    // Chạy một kịch bản trên `ob`, và đường cũ cùng thứ tự expert trên `oa`; trả kết quả nhóm.
    let run = |dev: &mut Device, steps: &[GroupStep], name: &str| -> Vec<f32> {
        dev.upload(oa, f32_bytes(&out0)).unwrap();
        dev.upload(ob, f32_bytes(&out0)).unwrap();
        let mut host_ids = ids.clone();
        let mut host_ws = ws.clone();
        let space = dev
            .moe_group_begin(&host_ids, &host_ws, n, hidden, inter)
            .unwrap()
            .expect("batch_tmp đủ chỗ");
        // Host có thể đổi nguồn ngay sau khi chép.
        host_ids.fill(u32::MAX);
        host_ws.fill(f32::NAN);
        let legacy = |dev: &mut Device, e: usize, out: u64| {
            let mj = MmaJob {
                mats: mats[e],
                toks: &lists[e],
                wts: &wts[e],
            };
            dev.mma_layer(&[mj], xd, out, hidden, inter).unwrap();
        };
        for step in steps {
            match step {
                GroupStep::Group(list) => {
                    let jobs: Vec<GroupJob> = list.iter().map(|&e| job(e)).collect();
                    dev.moe_group_run(space, &jobs, xd, ob, hidden, inter)
                        .unwrap();
                    for &e in list {
                        legacy(dev, e, oa);
                    }
                }
                GroupStep::Legacy(e) => {
                    legacy(dev, *e, ob);
                    legacy(dev, *e, oa);
                }
            }
        }
        let mut want = vec![0f32; n * hidden];
        dev.finish_into(oa, &mut want).unwrap();
        let mut got = vec![0f32; n * hidden];
        dev.finish_into(ob, &mut got).unwrap();
        assert!(
            want.iter().zip(&out0).any(|(w, o)| w != o),
            "{name}: phép thử suy biến, out không đổi"
        );
        assert!(want.iter().all(|v| v.is_finite()), "{name}: out có NaN/inf");
        assert_eq!(
            bits(&got),
            bits(&want),
            "{name}: nhóm lệch bit so với từng expert"
        );
        got
    };
    use GroupStep::{Group, Legacy};
    let basic = run(
        &mut dev,
        &[Group(vec![0, 7, 8]), Group(vec![2, 4]), Group(vec![1])],
        "3 + 2 + 1",
    );
    run(
        &mut dev,
        &[Group(vec![1, 2]), Group(vec![3])],
        "tách 1 + 17 | 607",
    );
    run(&mut dev, &[Group(vec![4, 2, 5])], "vừa 640 hàng");
    run(
        &mut dev,
        &[Group(vec![0, 8]), Group(vec![2])],
        "khoảng trống metadata",
    );
    run(
        &mut dev,
        &[Group(vec![0, 7]), Legacy(6), Group(vec![8, 1])],
        "nhóm, đường cũ 641 hàng, nhóm",
    );
    let reversed = run(
        &mut dev,
        &[Group(vec![8, 7, 0]), Group(vec![4, 2]), Group(vec![1])],
        "thứ tự đảo",
    );
    // Cùng tập expert, khác thứ tự: kết quả phải khác, nếu không phép so thứ tự là vô nghĩa.
    assert_ne!(
        bits(&basic),
        bits(&reversed),
        "thứ tự expert không ảnh hưởng: test yếu"
    );

    // Lần gọi sai bị từ chối trước khi xếp lệnh.
    let space = dev
        .moe_group_begin(&ids, &ws, n, hidden, inter)
        .unwrap()
        .unwrap();
    let three: Vec<GroupJob> = [1, 2, 3].into_iter().map(job).collect();
    assert!(
        dev.moe_group_run(space, &three, xd, ob, hidden, inter)
            .is_err(),
        "656 hàng"
    );
    let big = [job(6)];
    assert!(
        dev.moe_group_run(space, &big, xd, ob, hidden, inter)
            .is_err(),
        "641 hàng"
    );
    let mut past = job(8);
    past.at = ids.len() - past.m + 1;
    assert!(
        dev.moe_group_run(space, &[past], xd, ob, hidden, inter)
            .is_err(),
        "vượt metadata"
    );
    let mut bad_ids = ids.clone();
    bad_ids[3] = n as u32;
    assert!(
        dev.moe_group_begin(&bad_ids, &ws, n, hidden, inter)
            .is_err(),
        "token ngoài lô"
    );

    for three in mats {
        for m in three {
            dev.free_ptr(m.ptr);
        }
    }
    for p in [xd, oa, ob] {
        dev.free_ptr(p);
    }
    assert!(dev.release_batch_tmp().unwrap() > 0);
}
