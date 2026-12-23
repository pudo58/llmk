use super::*;
use crate::gguf::{GgmlType, OutValue, TensorOut, write_gguf};
#[test]
fn session_opens_and_loads_expert_through_cache() {
    let meta = vec![
        ("llama.block_count".into(), OutValue::U32(1)),
        ("llama.expert_count".into(), OutValue::U32(4)),
        ("llama.expert_used_count".into(), OutValue::U32(1)),
    ];
    let mut expert_data = vec![0u8; 800];
    for e in 0..4u8 {
        expert_data[e as usize * 200] = e + 1;
    }
    let tensors = vec![
        TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![4, 10],
            ty: GgmlType::F32,
            data: vec![0; 160],
        },
        TensorOut {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![200],
            ty: GgmlType::F32,
            data: expert_data,
        },
    ];
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-session-open-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let mut session = Session::open(&path, 10_000, 0).unwrap();
    let first = session
        .with_expert(
            ExpertKey {
                layer: 0,
                expert: 1,
            },
            |buf| Ok(buf[0]),
        )
        .unwrap();
    assert_eq!(first, 2);
    let again = session
        .with_expert(
            ExpertKey {
                layer: 0,
                expert: 1,
            },
            |buf| Ok(buf[0]),
        )
        .unwrap();
    assert_eq!(again, 2);
    assert_eq!(session.expert_cache().read_count(), 1);
    // Lỗi trong `f` không được giữ slot lại.
    let free = session.expert_cache().available();
    let key = ExpertKey {
        layer: 0,
        expert: 1,
    };
    let err = session.with_expert(key, |_| Err::<(), _>(SessionError::ForwardPending));
    assert!(matches!(err, Err(SessionError::ForwardPending)));
    assert_eq!(session.expert_cache().available(), free);
    let keys = [3u32, 1, 0, 1].map(|expert| ExpertKey { layer: 0, expert });
    let firsts = session
        .with_experts(&keys, |blobs| {
            Ok(blobs.iter().map(|b| b[0]).collect::<Vec<_>>())
        })
        .unwrap();
    assert_eq!(firsts, vec![4, 2, 1, 2]);
    // Expert 1 đã có trong cache; 3 và 0 mới đọc. Khoá lặp không đọc lại.
    assert_eq!(session.expert_cache().read_count(), 3);
    let err = session.with_experts(&keys, |_| Err::<(), _>(SessionError::ForwardPending));
    assert!(matches!(err, Err(SessionError::ForwardPending)));
    // Lỗi trong `f` được trả nguyên và không làm hỏng cache: lần sau vẫn trúng, không đọc thêm.
    let again = session
        .with_experts(&keys[..1], |blobs| Ok(blobs[0][0]))
        .unwrap();
    assert_eq!(again, 4);
    assert_eq!(session.expert_cache().read_count(), 3);
    assert!(session.resident_tensor("token_embd.weight").is_err());
    let err = session.step_token(7).unwrap_err();
    assert!(matches!(err, SessionError::ForwardPending));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn preload_reads_each_expert_once() {
    let meta = vec![
        ("llama.block_count".into(), OutValue::U32(1)),
        ("llama.expert_count".into(), OutValue::U32(4)),
        ("llama.expert_used_count".into(), OutValue::U32(1)),
    ];
    let mut expert_data = vec![0u8; 800];
    for e in 0..4u8 {
        expert_data[e as usize * 200] = e + 1;
    }
    let tensors = vec![TensorOut {
        name: "blk.0.ffn_gate_exps.weight".into(),
        dims: vec![200],
        ty: GgmlType::F32,
        data: expert_data,
    }];
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let path =
        std::env::temp_dir().join(format!("llmk-session-preload-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let mut session = Session::open(&path, 10_000, 0).unwrap();
    assert_eq!(session.plan().file.decision.mode, ExpertMode::Preload);
    assert_eq!(session.preload_routed_experts().unwrap(), 4);
    session.reset_expert_lru().unwrap();
    assert_eq!(session.expert_cache().read_count(), 4);
    assert_eq!(session.preload_routed_experts().unwrap(), 0);
    assert_eq!(session.expert_cache().read_count(), 4);
    let byte = session
        .with_expert(
            ExpertKey {
                layer: 0,
                expert: 1,
            },
            |buf| Ok(buf[0]),
        )
        .unwrap();
    assert_eq!(byte, 2);
    assert_eq!(session.expert_cache().read_count(), 4);
    let _ = std::fs::remove_file(&path);
}

/// Lô nhiều hàng thiếu đi qua nhánh đọc nhiều luồng (mỗi luồng một handle) và phải cho
/// đúng byte, kể cả hàng lặp trong lô và hàng đã có trong cache từ lần trước.
#[test]
fn session_gather_reads_many_rows_in_parallel() {
    const ROWS: usize = 300;
    let data: Vec<u8> = (0..ROWS * 4)
        .flat_map(|i| (i as f32 * 0.5 - 7.0).to_le_bytes())
        .collect();
    let tensors = vec![TensorOut {
        name: "token_embd.weight".into(),
        dims: vec![4, ROWS as u64],
        ty: GgmlType::F32,
        data: data.clone(),
    }];
    let bytes = write_gguf(&[], &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-session-par-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let mut session = Session::open(&path, 10_000_000, 0).unwrap();
    let table = session.gather_plan("token_embd.weight").unwrap();
    let first: Vec<u32> = (0..200u32).map(|i| (i * 37 + 11) % ROWS as u32).collect();
    let second: Vec<u32> = (0..120u32)
        .map(|i| (i * 53 + 5) % ROWS as u32)
        .chain(first[..20].iter().copied())
        .collect();
    for (round, rows) in [&first, &second, &first].into_iter().enumerate() {
        let mut buf = vec![0u8; rows.len() * 16];
        session.gather_rows(table, rows, &mut buf).unwrap();
        for (i, &r) in rows.iter().enumerate() {
            let want = &data[r as usize * 16..(r as usize + 1) * 16];
            assert_eq!(&buf[i * 16..(i + 1) * 16], want, "vòng {round}, hàng {r}");
        }
    }
    let _ = std::fs::remove_file(&path);
}

/// Gom hai nửa cho cùng byte; lượt bỏ dở không lẫn vào lượt sau và không đổi cache hàng.
#[test]
fn rows_can_be_requested_early_and_abandoned() {
    const ROWS: usize = 400;
    let data: Vec<u8> = (0..ROWS * 4)
        .flat_map(|i| (i as f32 * 0.25 + 3.0).to_le_bytes())
        .collect();
    let tensors = vec![TensorOut {
        name: "token_embd.weight".into(),
        dims: vec![4, ROWS as u64],
        ty: GgmlType::F32,
        data: data.clone(),
    }];
    let bytes = write_gguf(&[], &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-session-wait-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let mut session = Session::open(&path, 10_000_000, 0).unwrap();
    let table = session.gather_plan("token_embd.weight").unwrap();
    let pick =
        |step: u32, n: u32| -> Vec<u32> { (0..n).map(|i| (i * step + 7) % ROWS as u32).collect() };
    let lost = table.gather_begin(&mut session, &pick(31, 60)).unwrap();
    drop(lost);
    // Hàng của lượt bỏ dở vẫn chưa ở trong cache.
    for (rows, read) in [
        ([pick(31, 60), vec![7, 38]].concat(), 60),
        (pick(31, 60), 0),
        (vec![9], 1),
        (Vec::new(), 0),
    ] {
        let mut wait = table.gather_begin(&mut session, &rows).unwrap();
        let got = wait.rows(&session).unwrap().to_vec();
        for (&r, got) in rows.iter().zip(got.as_chunks::<16>().0) {
            assert_eq!(got, &data[r as usize * 16..(r as usize + 1) * 16], "{r}");
        }
        assert_eq!(table.gather_done(&mut session, wait).unwrap(), read * 16);
    }
    // Lượt sau chen vào thì lượt trước báo lỗi, không đợi mãi.
    let mut old = table.gather_begin(&mut session, &pick(29, 90)).unwrap();
    let mut new = table.gather_begin(&mut session, &pick(23, 90)).unwrap();
    assert!(new.rows(&session).is_ok());
    assert!(old.rows(&session).is_err());
    assert!(table.gather_begin(&mut session, &[ROWS as u32]).is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn session_gather_reuses_row_cache() {
    let mut rows = vec![0u8; 64];
    for r in 0..4u8 {
        rows[r as usize * 16] = r;
    }
    let tensors = vec![TensorOut {
        name: "token_embd.weight".into(),
        dims: vec![4, 4],
        ty: GgmlType::F32,
        data: rows,
    }];
    let bytes = write_gguf(&[], &tensors).unwrap();
    let path =
        std::env::temp_dir().join(format!("llmk-session-gather-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let mut session = Session::open(&path, 10_000, 0).unwrap();
    let mut buf = [0u8; 16];
    let moved = session
        .gather_tensor_rows("token_embd.weight", &[2], &mut buf)
        .unwrap();
    assert_eq!(moved, 16);
    assert_eq!(buf[0], 2);
    let table = session.gather_plan("token_embd.weight").unwrap();
    assert_eq!(table.row_bytes(), 16);
    assert_eq!(table.ty(), GgmlType::F32);
    assert!(session.gather_rows(table, &[4], &mut buf).is_err());
    buf.fill(0);
    let moved_again = session.gather_rows(table, &[2], &mut buf).unwrap();
    assert_eq!(buf[0], 2);
    assert_eq!(moved_again, 0);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn session_rejects_when_resident_overflows_ram() {
    let tensors = vec![TensorOut {
        name: "output.weight".into(),
        dims: vec![500],
        ty: GgmlType::F32,
        data: vec![0; 2000],
    }];
    let bytes = write_gguf(&[], &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-session-ram-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = Session::open(&path, 1000, 0);
    let _ = std::fs::remove_file(&path);
    assert!(matches!(out, Err(SessionError::CannotRun { .. })));
}
