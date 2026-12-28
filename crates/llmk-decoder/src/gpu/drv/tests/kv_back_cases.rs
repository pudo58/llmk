//! Hai lần đọc K/V cùng treo: lấy đúng lớp theo thứ tự, đúng giá trị FP16.

use super::super::dense::KvForm;
use super::*;

#[test]
#[ignore = "cần GPU CUDA"]
fn two_layers_of_kv_come_back_in_order() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    // Quá một phần của `widen_half`; lượt sau dài hơn nên phải cấp lại buffer ghim.
    for (n, form) in [
        (1000usize, KvForm::Side),
        (150_000, KvForm::Side),
        (150_000, KvForm::Half),
    ] {
        let table = |layer: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * 7 + layer * 13) % 2048) as f32 * 0.25 - 200.0)
                .collect()
        };
        let mut ptrs = Vec::new();
        for layer in 0..6 {
            let bytes: Vec<u8> = llmk_cpu::narrow_half(&table(layer))
                .iter()
                .flat_map(|h| h.to_le_bytes())
                .collect();
            let ptr = dev.alloc(bytes.len()).unwrap();
            dev.upload(ptr, &bytes).unwrap();
            ptrs.push(ptr);
        }
        let take = |dev: &mut Device, layer: usize, later: usize| {
            // Nối vào sau phần đã có.
            let (mut k, mut v) = (vec![7.0], vec![8.0]);
            dev.kv_back_take([&mut k, &mut v], later).unwrap();
            assert!(k[0] == 7.0 && k[1..] == table(2 * layer), "K lớp {layer}");
            assert!(
                v[0] == 8.0 && v[1..] == table(2 * layer + 1),
                "V lớp {layer}"
            );
        };
        let pair = |layer: usize| [ptrs[2 * layer], ptrs[2 * layer + 1]];
        dev.kv_back_start(pair(0), n * 2, form).unwrap();
        for layer in 1..3 {
            dev.kv_back_start(pair(layer), n * 2, form).unwrap();
            take(&mut dev, layer - 1, 1);
        }
        take(&mut dev, 2, 0);
        // Mỗi lần đọc chỉ lấy một lần.
        assert!(
            dev.kv_back_take([&mut Vec::new(), &mut Vec::new()], 0)
                .is_err()
        );
        for ptr in ptrs {
            dev.free_ptr(ptr);
        }
    }
}
