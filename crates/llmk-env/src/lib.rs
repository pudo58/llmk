//! Nơi duy nhất đọc biến môi trường `LLMK_*`.
//!
//! Mỗi biến khai báo một lần ở đây cùng kiểu giá trị. Các crate khác gọi `llmk_env::TÊN.on()`,
//! `.parse()`, `.raw()` thay vì `std::env::var`. Test `registry` bảo đảm mọi tên `LLMK_*` trong
//! mã nguồn và trong bảng README đều có ở đây, và không file nào khác tự đọc môi trường.
//!
//! Module này không cache. Chỗ gọi nào cần chốt giá trị theo tiến trình thì tự giữ `OnceLock`.
//!
//! `set_tuned` thêm một lớp giá trị do `llmk tune` chọn. Lớp này chỉ có hiệu lực với biến chưa
//! đặt trong môi trường, nên giá trị người dùng đặt luôn thắng.

use std::ffi::OsString;
use std::str::FromStr;
use std::sync::RwLock;

static TUNED: RwLock<Vec<(&'static str, String)>> = RwLock::new(Vec::new());

fn tuned(name: &str) -> Option<String> {
    let table = TUNED.read().unwrap_or_else(|err| err.into_inner());
    table
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| v.clone())
}

/// Đặt giá trị tune cho `var`. Trả `false` và không đổi gì khi người dùng đã đặt biến này
/// trong môi trường hoặc giá trị sai kiểu. Gọi trước khi runtime đọc cấu hình.
pub fn set_tuned(var: &'static Var, value: &str) -> bool {
    if var.is_user_set() || var.validate(value).is_err() {
        return false;
    }
    let mut table = TUNED.write().unwrap_or_else(|err| err.into_inner());
    table.retain(|(n, _)| *n != var.name);
    table.push((var.name, value.trim().to_owned()));
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Mặc định bật, `0` tắt.
    On,
    /// Mặc định tắt, `1` bật.
    Off,
    /// Bật khi biến được đặt, giá trị bất kỳ.
    Present,
    /// Số nguyên không âm.
    Int,
    /// Chuỗi hoặc đường dẫn.
    Text,
}

#[derive(Debug)]
pub struct Var {
    pub name: &'static str,
    pub kind: Kind,
    /// Mặc định để hiển thị. `auto` nghĩa là chỗ gọi tự chọn.
    pub default: &'static str,
}

impl Var {
    /// Giá trị đã bỏ khoảng trắng hai đầu. `None` khi chưa đặt hoặc không phải Unicode.
    /// Biến chưa đặt trong môi trường thì lấy giá trị tune nếu có.
    pub fn raw(&self) -> Option<String> {
        match std::env::var_os(self.name) {
            Some(value) => value.to_str().map(|v| v.trim().to_owned()),
            None => tuned(self.name),
        }
    }

    pub fn os(&self) -> Option<OsString> {
        std::env::var_os(self.name).or_else(|| tuned(self.name).map(OsString::from))
    }

    pub fn is_set(&self) -> bool {
        self.os().is_some()
    }

    /// Người dùng đã đặt biến này trong môi trường (không tính giá trị tune).
    pub fn is_user_set(&self) -> bool {
        std::env::var_os(self.name).is_some()
    }

    /// Giá trị có hợp kiểu của biến không.
    pub fn validate(&self, value: &str) -> Result<(), &'static str> {
        self.problem(value).map_or(Ok(()), Err)
    }

    /// Công tắc theo `kind`. Biến `Int` và `Text` tính là bật khi được đặt.
    pub fn on(&self) -> bool {
        match self.kind {
            Kind::On => self.raw().is_none_or(|v| v != "0"),
            Kind::Off => self.raw().is_some_and(|v| v == "1"),
            Kind::Present | Kind::Int | Kind::Text => self.is_set(),
        }
    }

    /// `None` khi chưa đặt hoặc không phân tích được. Chỗ gọi chọn mặc định.
    pub fn parse<T: FromStr>(&self) -> Option<T> {
        self.raw()?.parse().ok()
    }

    fn problem(&self, value: &str) -> Option<&'static str> {
        let value = value.trim();
        match self.kind {
            Kind::On | Kind::Off if !matches!(value, "0" | "1") => Some("cần 0 hoặc 1"),
            Kind::Int if value.parse::<u64>().is_err() => Some("cần số nguyên không âm"),
            _ => None,
        }
    }
}

macro_rules! vars {
    ($($ident:ident = $kind:ident, $default:literal;)*) => {
        $(pub const $ident: Var = Var {
            name: concat!("LLMK_", stringify!($ident)),
            kind: Kind::$kind,
            default: $default,
        };)*
        /// Mọi biến đã khai báo, theo thứ tự trong file.
        pub const VARS: &[&Var] = &[$(&$ident),*];
    };
}

vars! {
    // Chung
    THREADS = Int, "3/4 số luồng logic";
    PROFILE = Present, "tắt";
    TIMING = Off, "tắt";
    PLAN = Off, "tắt";
    LOGITS_DUMP = Text, "";
    ACT_F32 = Off, "tắt";
    FORCE_SCALAR = Off, "tắt";
    // Cache expert RAM và đọc SSD
    DIRECT_IO = On, "bật";
    PAR_READ = Int, "4";
    READ_GAP = Int, "1";
    READ_RUN = Int, "16";
    ROW_READ = Int, "16";
    // Prefill
    PREFILL_BATCH = Int, "4096";
    PREFILL_TAIL = Int, "auto";
    PREFILL_WARM = Int, "128";
    PREFILL_WARM_RAM = On, "bật";
    PREFILL_STREAM = On, "bật";
    PREFILL_GPU = On, "bật";
    PREFILL_GEMM = Off, "tắt";
    PREFILL_DEFER = On, "bật";
    PREFILL_ARENA = On, "bật";
    // GPU
    GPU_ROUTE = On, "bật";
    GPU_ATTN = On, "bật";
    GPU_PLE_OVERLAP = On, "bật";
    GPU_VEC_ASYNC = On, "bật";
    GPU_PLE_READ = Int, "48";
    GPU_PLE_PARTS = Int, "2";
    GPU_INDEX_POOL = On, "bật";
    GPU_ROPE_REUSE = On, "bật";
    GPU_KV_TAKE = On, "bật";
    GPU_SHARED_DMA = On, "bật";
    GPU_STAGE_NT = On, "bật";
    GPU_STAGE_THREADS = Int, "4";
    GPU_KEEP_WARM = On, "bật";
    GPU_BATCH_ASYNC = On, "bật";
    GPU_ROWS_TILE = On, "bật";
    GPU_ATTN_SPARSE = On, "bật";
    GPU_DELTANET = On, "bật";
    GPU_HC_BATCH = On, "bật";
    GPU_HC_MMA = Int, "5";
    GPU_IDX_BATCH = On, "bật";
    GPU_DENSE_GEMM = On, "bật";
    GPU_DENSE_STAGE = Int, "7";
    GPU_DENSE_WINDOW = Int, "512";
    GPU_DENSE_TILE = Text, "32x32";
    GPU_PROJ_TILE = On, "bật";
    GPU_MOE_ROUTE_BATCH = On, "bật";
    GPU_MOE_COMB_BATCH = On, "bật";
    GPU_MOE_MMA = On, "bật";
    GPU_MOE_MMA_MIN = Int, "16";
    GPU_MOE_COLD = On, "bật";
    GPU_MOE_OVERLAP = On, "bật";
    GPU_MOE_GROUP = Int, "3";
    GPU_EXPERT_LRU_INDEX = Int, "0";
    GPU_GEMM_R = On, "bật";
    GPU_ATTN_GROUP = On, "bật";
    GPU_ATTN_FAST = On, "bật";
    GPU_ATTN_SPLIT = On, "bật";
    GPU_RECUR_FAST = On, "bật";
    GPU_MOE_FAST = On, "bật";
    GPU_EXPERT_CAP = Int, "auto";
    GPU_EXPERT_ARENA = On, "bật";
    GPU_INSERT = Int, "2";
    GPU_ADMIT = Int, "16";
    GPU_G1 = Int, "auto";
    GPU_G2 = Int, "2";
    GPU_G3 = Int, "0";
    GPU_G4 = Int, "0";
    VERIFY = Int, "0";
    GPU_KERNEL_PROFILE = Off, "tắt";
    GPU_MEM = Off, "tắt";
    GPU_VRAM_LIMIT = Int, "tắt";
    GPU_PIN_RAM = Int, "auto";
    GPU_PREFETCH = On, "bật";
    GPU_PREFETCH_RING = Int, "4";
    GPU_PREFETCH_MAX = Int, "128";
    GPU_PREFETCH_LATE = On, "bật";
    // Chỉ dùng trong test model thật
    GGUF = Text, "";
    QWEN4_GGUF = Text, "";
    RAM = Text, "24 GiB";
}

pub fn find(name: &str) -> Option<&'static Var> {
    VARS.iter().copied().find(|v| v.name == name)
}

/// Cảnh báo cho biến `LLMK_*` lạ (thường là gõ sai tên) và giá trị sai kiểu.
/// Giá trị sai kiểu vẫn rơi về mặc định như trước, hàm này chỉ làm việc đó lộ ra.
pub fn check() -> Vec<String> {
    let mut out = Vec::new();
    for (name, value) in std::env::vars_os() {
        let Some(name) = name.to_str().filter(|n| n.starts_with("LLMK_")) else {
            continue;
        };
        let Some(var) = find(name) else {
            out.push(format!("{name}: biến không tồn tại, bị bỏ qua"));
            continue;
        };
        match value.to_str() {
            Some(value) => {
                if let Some(why) = var.problem(value) {
                    out.push(format!(
                        "{name}={value}: {why}, dùng mặc định ({})",
                        var.default
                    ));
                }
            }
            None if var.kind != Kind::Text => {
                out.push(format!("{name}: giá trị không phải Unicode"))
            }
            None => {}
        }
    }
    out.sort();
    out
}

/// Xoá mọi biến `LLMK_*` của tiến trình hiện tại khỏi môi trường mà `cmd` truyền cho tiến trình
/// con. Test chạy binary dùng hàm này để môi trường của người chạy test không lẫn vào.
pub fn scrub(cmd: &mut std::process::Command) -> &mut std::process::Command {
    for (name, _) in std::env::vars_os() {
        if name.to_str().is_some_and(|n| n.starts_with("LLMK_")) {
            cmd.env_remove(name);
        }
    }
    cmd
}

/// Cấu hình đang có hiệu lực: giá trị đã đặt, hoặc mặc định.
pub fn describe() -> Vec<(&'static str, String)> {
    VARS.iter()
        .map(|v| (v.name, v.raw().unwrap_or_else(|| v.default.to_owned())))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_prefixed() {
        for (i, v) in VARS.iter().enumerate() {
            assert!(v.name.starts_with("LLMK_"));
            assert!(VARS[..i].iter().all(|o| o.name != v.name), "{}", v.name);
        }
    }

    #[test]
    fn tuned_value_applies_only_to_unset_variables() {
        // Biến này không được đặt trong môi trường test và không test nào khác đọc nó.
        assert!(!GPU_DENSE_TILE.is_user_set());
        assert_eq!(GPU_DENSE_TILE.raw(), None);
        assert!(set_tuned(&GPU_DENSE_TILE, " 16x16 "));
        assert_eq!(GPU_DENSE_TILE.raw().as_deref(), Some("16x16"));
        assert!(GPU_DENSE_TILE.is_set());
        assert!(!GPU_DENSE_TILE.is_user_set());
        assert!(set_tuned(&GPU_DENSE_TILE, "32x32"));
        assert_eq!(GPU_DENSE_TILE.raw().as_deref(), Some("32x32"));
        assert!(!set_tuned(&GPU_ROUTE, "bật"), "giá trị sai kiểu bị từ chối");
        assert!(GPU_ROUTE.on());
    }

    #[test]
    fn value_problems_follow_kind() {
        assert!(GPU_ROUTE.problem("0").is_none());
        assert!(GPU_ROUTE.problem(" 1 ").is_none());
        assert!(GPU_ROUTE.problem("off").is_some());
        assert!(PAR_READ.problem("8").is_none());
        assert!(PAR_READ.problem("abc").is_some());
        assert!(PAR_READ.problem("-1").is_some());
        assert!(PROFILE.problem("anything").is_none());
        assert!(GPU_DENSE_TILE.problem("16x64").is_none());
    }
}
