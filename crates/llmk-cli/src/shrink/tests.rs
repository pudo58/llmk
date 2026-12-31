use super::*;
use llmk_core::{OutValue, TensorOut, write_gguf};

const DIMS: [u64; 2] = [256, 4];

/// Thư mục tạm, tự xoá.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("llmk-shrink-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn files(&self) -> usize {
        self.0.read_dir().unwrap().count()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Bốn khối Q6_K có bước 1/64, hệ số nhóm 1 và mã thay đổi theo `seed`.
fn q6(seed: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for block in 0..4 {
        out.extend((0..192).map(|i| (i * 37 + block * 11 + seed * 29 + i * i) as u8));
        out.extend([1u8; 16]);
        out.extend(llmk_cpu::f32_to_f16(1. / 64.).to_le_bytes());
    }
    out
}

fn q4(seed: u8) -> Vec<u8> {
    (0..576).map(|i| (i * 7) as u8 ^ seed).collect()
}

fn gguf(arch: &str, tensors: &[(&str, GgmlType, Vec<u8>)]) -> Vec<u8> {
    let tensors: Vec<TensorOut> = tensors
        .iter()
        .map(|(name, ty, data)| TensorOut {
            name: name.to_string(),
            dims: DIMS.to_vec(),
            ty: *ty,
            data: data.clone(),
        })
        .collect();
    // Lớp 1 là MTP.
    let meta = [
        ("general.architecture".into(), OutValue::Str(arch.into())),
        (format!("{arch}.block_count"), OutValue::U32(2)),
        (format!("{arch}.nextn_predict_layers"), OutValue::U32(1)),
    ];
    write_gguf(&meta, &tensors).unwrap()
}

const DOWN: &str = "blk.0.ffn_down_exps.weight";
const SHARED: &str = "blk.0.ffn_down_shexp.weight";

#[test]
fn only_the_down_experts_change() {
    let dir = Dir::new("ok");
    let (q4k, q6k) = (GgmlType::Q4K, GgmlType::Q6K);
    let tensors = [
        ("output.weight", q6k, q6(1)),
        (DOWN, q6k, q6(2)),
        (SHARED, q6k, q6(3)),
        ("blk.0.ffn_gate_exps.weight", q4k, q4(1)),
        ("blk.0.ffn_up_exps.weight", q4k, q4(2)),
        ("blk.1.ffn_down_exps.weight", q6k, q6(4)),
        ("blk.1.ffn_up_exps.weight", q4k, q4(3)),
    ];
    let before = gguf("qwen4exp", &tensors);
    let (model, out) = (dir.at("m.gguf"), dir.at("new.gguf"));
    fs::write(&model, &before).unwrap();
    run(&model, &out).unwrap();
    assert_eq!(fs::read(&model).unwrap(), before);
    assert_eq!(dir.files(), 2); // không còn file .part

    // File mới phải trùng từng byte với file ghi thẳng từ các tensor đã đổi.
    let want: Vec<(&str, GgmlType, Vec<u8>)> = tensors
        .iter()
        .map(|(name, ty, data)| match *name == DOWN || *name == SHARED {
            true => (*name, q4k, repack(data).unwrap().0),
            false => (*name, *ty, data.clone()),
        })
        .collect();
    let mut want = gguf("qwen4exp", &want);
    want.resize(want.len().next_multiple_of(32), 0);
    let after = fs::read(&out).unwrap();
    assert!(after == want);
    assert!(after.len() < before.len());

    let [all, err] = repack(&tensors[1].2).unwrap().1;
    assert!(all > 0. && err > 0. && err < 0.01 * all, "{err} {all}");
    assert!(run(&model, &out).unwrap_err().contains("đã có"));
    let err = run(&out, &dir.at("x")).unwrap_err();
    assert!(err.contains("không còn gì"), "{err}");
}

#[test]
fn wrong_input_leaves_nothing_behind() {
    let dir = Dir::new("bad");
    let out = dir.at("new.gguf");
    let mut broken = q6(1);
    broken[208..210].copy_from_slice(&0x7c00u16.to_le_bytes()); // bước vô cực
    let file = |arch, ty, data| gguf(arch, &[(DOWN, ty, data)]);
    let cases = [
        (
            "arch",
            file("qwen3moe", GgmlType::Q6K, q6(1)),
            "chỉ dùng cho Qwen4",
        ),
        (
            "gate",
            gguf(
                "qwen4exp",
                &[
                    (DOWN, GgmlType::Q6K, q6(1)),
                    ("blk.0.ffn_up_exps.weight", GgmlType::Q6K, q6(2)),
                ],
            ),
            "Q4_K_M",
        ),
        (
            "inf",
            file("qwen4exp", GgmlType::Q6K, broken),
            "không hữu hạn",
        ),
        ("junk", vec![0xff; 64], ""),
    ];
    for (name, body, want) in cases {
        let model = dir.at(name);
        fs::write(&model, body).unwrap();
        let err = run(&model, &out).unwrap_err();
        assert!(err.contains(want), "{name}: {err}");
    }
    let part = dir.at("new.gguf.part");
    assert!(!out.exists() && !part.exists());
    // File .part có sẵn không phải của lần chạy này: không đụng vào.
    let model = dir.at("good");
    fs::write(&model, file("qwen4exp", GgmlType::Q6K, q6(1))).unwrap();
    fs::write(&part, b"x").unwrap();
    assert!(run(&model, &out).unwrap_err().contains("đã có"));
    assert_eq!(fs::read(&part).unwrap(), b"x");
    fs::remove_file(&part).unwrap();
    run(&model, &out).unwrap();
}
