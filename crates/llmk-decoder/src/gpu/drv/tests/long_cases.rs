//! Hàng K/V 8 bit bung trên card phải trùng bit với nhân trên CPU, ở đúng ô.

use super::*;
use crate::gpu::drv::PackedRows;
use llmk_consts::decoder::exp::long::{FILL, KV_HEADS, KV_ROW, POOL, RING};

struct Packed {
    bytes: Vec<i8>,
    scale: Vec<f32>,
}

impl Packed {
    fn new(rows: usize) -> Self {
        let byte = |i: usize| (i.wrapping_mul(0x9E37_79B9) >> 13) as u8 as i8;
        Self {
            bytes: (0..rows * KV_ROW).map(byte).collect(),
            scale: (0..rows * KV_HEADS)
                .map(|i| 1.0 / (i % 97 + 3) as f32)
                .collect(),
        }
    }

    fn row(&self, at: usize) -> (&[i8], &[f32]) {
        (
            &self.bytes[at * KV_ROW..][..KV_ROW],
            &self.scale[at * KV_HEADS..][..KV_HEADS],
        )
    }

    /// Hàng `at` trong bản đọc về `card`, K rồi V, vùng `cap` hàng, ở ô `slot`.
    fn check(&self, at: usize, card: &[f32], cap: usize, slot: usize) {
        let (bytes, scale) = self.row(at);
        for (i, &byte) in bytes.iter().enumerate() {
            let want = f32::from(byte) * scale[i / 256];
            let got = card[i / 512 * cap * 512 + slot * 512 + i % 512];
            assert_eq!(got.to_bits(), want.to_bits(), "hàng {at}, ô {slot}, số {i}");
        }
    }
}

#[test]
fn packed_rows_unfold_into_their_slots() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let rows = Packed::new(5000);
    dev.long_open(2).unwrap();
    let pool = dev.long_ptrs().nth(1).unwrap();
    let zero = vec![0u8; POOL * KV_ROW * 4];
    dev.upload(pool, &zero).unwrap();
    let fill = |dev: &mut Device, list: &[(u32, u32)]| {
        let port = dev.long_box(1).unwrap();
        port.write(list, |at| rows.row(at)).unwrap();
        dev.long_enter(1, 9).unwrap();
        assert_eq!(dev.attn_kv[1], (pool, POOL, 9));
        let v = pool + (POOL * 2048) as u64;
        dev.long_fill(1, pool, v).unwrap();
        dev.long_leave(1);
        let mut card = vec![0f32; POOL * KV_ROW];
        dev.finish_into(pool, &mut card).unwrap();
        card
    };
    // Đầy hộp, ô rải khắp vùng.
    let full: Vec<(u32, u32)> = (0..FILL as u32)
        .map(|i| (i * 2 % 4999, (i * 4 + 1) % POOL as u32))
        .collect();
    let card = fill(&mut dev, &full);
    for &(at, slot) in &full {
        rows.check(at as usize, &card, POOL, slot as usize);
    }
    assert!(card[..512].iter().all(|v| *v == 0.0), "ô 0 không ai ghi");
    // Lần sau ít hàng hơn: hàng thừa của hộp không được chạy lại.
    let few = [(4999, 1), (3, RING as u32)];
    let next = fill(&mut dev, &few);
    for &(at, slot) in &few {
        rows.check(at as usize, &next, POOL, slot as usize);
    }
    rows.check(full[1].0 as usize, &next, POOL, full[1].1 as usize);
    let port = dev.long_box(1).unwrap();
    assert!(
        port.write(&vec![(0, 0); FILL + 1], |at| rows.row(at))
            .is_err()
    );
}

#[test]
fn a_whole_layer_loads_into_the_stage() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let rows = Packed::new(5000);
    let all = PackedRows {
        count: 5000,
        row: &|at| rows.row(at),
    };
    assert!(dev.long_load(0, all).is_err(), "chưa có vùng tạm");
    dev.long_stage(5100).unwrap();
    dev.long_load(0, all).unwrap();
    let (stage, cap, have) = dev.attn_kv[0];
    assert!(cap >= 5100 && have == 5000);
    let mut card = vec![0f32; cap * KV_ROW];
    dev.finish_into(stage, &mut card).unwrap();
    for at in [0, 1, 4095, 4096, 4999] {
        rows.check(at, &card, cap, at);
    }
    dev.long_leave(0);
    dev.long_stage_free().unwrap();
    assert_eq!(dev.attn_kv[0], (0, 0, 0));
}

/// Chat ngắn chen giữa hai lượt của chuỗi dài, và lượt dài hỏng giữa chừng: không rò, không trả hai lần.
#[test]
fn short_chats_in_between_leave_nothing_behind() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let rows = Packed::new(600);
    let all = PackedRows {
        count: 600,
        row: &|at| rows.row(at),
    };
    dev.long_open(3).unwrap();
    let ours: Vec<u64> = dev.long_ptrs().take(3).collect();
    let held = dev.mem.bytes;
    for _ in 0..3 {
        for slot in 0..3 {
            dev.attn_kv_reserve(slot, 300, 512, false).unwrap();
            assert!(!ours.contains(&dev.attn_kv[slot].0));
        }
        dev.long_open(3).unwrap();
        assert!(dev.attn_kv.is_empty());
        assert_eq!(dev.mem.bytes, held);
        // Lỗi sau khi đã trỏ vào vùng chung: chuỗi khác vào thì phải cấp vùng riêng.
        dev.long_stage(700).unwrap();
        dev.long_load(1, all).unwrap();
        dev.long_enter(2, 0).unwrap();
        dev.long_forget();
        assert!(!dev.long_on() && dev.attn_kv.iter().all(|kv| kv.0 == 0));
        dev.long_stage_free().unwrap();
    }
    let era = dev.long_era();
    dev.long_free();
    assert!(dev.long_era() > era && dev.long_ptrs().all(|ptr| ptr == 0));
}
