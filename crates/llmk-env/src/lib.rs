//! Nơi duy nhất đọc biến môi trường `LLMK_*`.
//!
//! Mỗi biến khai báo một lần ở đây cùng kiểu giá trị. Các crate khác gọi `llmk_env::TÊN.on()`,
//! `.parse()`, `.raw()` thay vì `std::env::var`. Test `registry` bảo đảm mọi tên `LLMK_*` trong
//! mã nguồn và trong bảng của docs/GUIDE đều có ở đây, và không file nào khác tự đọc môi trường.
//!
//! Module này không cache. Chỗ gọi nào cần chốt giá trị theo tiến trình thì tự giữ `OnceLock`.
//!
//! `set_tuned` thêm một lớp giá trị do `llmk tune` chọn. Lớp này chỉ có hiệu lực với biến chưa
//! đặt trong môi trường, nên giá trị người dùng đặt luôn thắng.

mod lang;
pub use lang::{Lang, choose_lang, lang, set_lang};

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

/// Mặc định của biến, theo ngôn ngữ đang dùng.
fn shown(default: &'static str) -> &'static str {
    match default {
        "tắt" => tr!("tắt", "off"),
        "bật" => tr!("bật", "on"),
        "cạnh model" => tr!("cạnh model", "next to the model"),
        "3/4 số luồng logic" => tr!("3/4 số luồng logic", "3/4 of the logical threads"),
        other => other,
    }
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
            Kind::On | Kind::Off if !matches!(value, "0" | "1") => {
                Some(tr!("cần 0 hoặc 1", "needs 0 or 1"))
            }
            Kind::Int if value.parse::<u64>().is_err() => Some(tr!(
                "cần số nguyên không âm",
                "needs a non-negative integer"
            )),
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
    DETERMINISTIC = Off, "tắt";
    LOGITS_DUMP = Text, "";
    ACT_F32 = Off, "tắt";
    FORCE_SCALAR = Off, "tắt";
    // Cache expert RAM và đọc SSD
    LOAD_READ = Int, "4";
    PAR_READ = Int, "4";
    READ_GAP = Int, "1";
    READ_RUN = Int, "16";
    ROW_READ = Int, "16";
    // Prefill
    PREFILL_BATCH = Int, "4096";
    PREFILL_TAIL = Int, "auto";
    PREFILL_WARM = Int, "128";
    PREFILL_GPU = On, "bật";
    // GPU
    GPU_PLE_READ = Int, "48";
    GPU_HC_MMA = Int, "6";
    GPU_INT8 = On, "bật";
    GPU_DENSE_WINDOW = Int, "512";
    GPU_MOE_MMA_MIN = Int, "16";
    GPU_EXPERT_CAP = Int, "auto";
    GPU_KV_STEP = Int, "auto";
    GPU_INSERT = Int, "2";
    GPU_ADMIT = Int, "16";
    GPU_G1 = Int, "auto";
    GPU_G3 = On, "bật";
    GPU_G4 = Int, "2";
    GPU_FLOW = Int, "auto";
    RELAY_STALL = Int, "tắt";
    VERIFY = Int, "auto";
    ROUTE_TRACE = Text, "";
    GPU_KERNEL_PROFILE = Off, "tắt";
    GPU_MEM = Off, "tắt";
    GPU_VRAM_LIMIT = Int, "tắt";
    SHARE = On, "bật";
    HABIT = Text, "cạnh model";
    BOOKS = Text, "cạnh model";
    LONG_CTX = Int, "16384";
    GPU_PIN_RAM = Int, "auto";
    GPU_PREFETCH_RING = Int, "4";
    GPU_PREFETCH_MAX = Int, "128";
    // Chỉ dùng trong test model thật
    GGUF = Text, "";
    QWEN4_GGUF = Text, "";
    QWEN36_GGUF = Text, "";
    RAM = Text, "24 GiB";
    TEST_GPU = Off, "tắt";
    // Ngôn ngữ của chữ in ra, xem `lang.rs`
    LANG = Text, "auto";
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
            out.push(text!(
                "{name}: biến không tồn tại, bị bỏ qua",
                "{name}: no such variable, ignored"
            ));
            continue;
        };
        match value.to_str() {
            Some(value) => {
                if let Some(why) = var.problem(value) {
                    out.push(text!(
                        "{name}={value}: {why}, dùng mặc định ({})",
                        "{name}={value}: {why}, using the default ({})",
                        shown(var.default)
                    ));
                }
            }
            None if var.kind != Kind::Text => out.push(text!(
                "{name}: giá trị không phải Unicode",
                "{name}: the value is not Unicode"
            )),
            None => {}
        }
    }
    out.sort();
    out
}

/// Xoá mọi biến `LLMK_*` của tiến trình hiện tại khỏi môi trường mà `cmd` truyền cho tiến trình
/// con, và đặt tiếng Việt cho nó. Test chạy binary dùng hàm này để môi trường và ngôn ngữ của máy chạy
/// test không lẫn vào.
pub fn scrub(cmd: &mut std::process::Command) -> &mut std::process::Command {
    for (name, _) in std::env::vars_os() {
        if name.to_str().is_some_and(|n| n.starts_with("LLMK_")) {
            cmd.env_remove(name);
        }
    }
    cmd.env(LANG.name, "vi")
}

/// Cấu hình đang có hiệu lực: giá trị đã đặt, hoặc mặc định.
pub fn describe() -> Vec<(&'static str, String)> {
    VARS.iter()
        .map(|v| {
            (
                v.name,
                v.raw().unwrap_or_else(|| shown(v.default).to_owned()),
            )
        })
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
        assert!(!ROUTE_TRACE.is_user_set());
        assert_eq!(ROUTE_TRACE.raw(), None);
        assert!(set_tuned(&ROUTE_TRACE, " a.txt "));
        assert_eq!(ROUTE_TRACE.raw().as_deref(), Some("a.txt"));
        assert!(ROUTE_TRACE.is_set());
        assert!(!ROUTE_TRACE.is_user_set());
        assert!(set_tuned(&ROUTE_TRACE, "b.txt"));
        assert_eq!(ROUTE_TRACE.raw().as_deref(), Some("b.txt"));
        assert!(!set_tuned(&PREFILL_GPU, "bật"), "sai kiểu bị từ chối");
        assert!(PREFILL_GPU.on());
    }

    #[test]
    fn value_problems_follow_kind() {
        assert!(PREFILL_GPU.problem("0").is_none());
        assert!(PREFILL_GPU.problem(" 1 ").is_none());
        assert!(PREFILL_GPU.problem("off").is_some());
        assert!(PAR_READ.problem("8").is_none());
        assert!(PAR_READ.problem("abc").is_some());
        assert!(PAR_READ.problem("-1").is_some());
        assert!(PROFILE.problem("anything").is_none());
        assert!(ROUTE_TRACE.problem("trace.txt").is_none());
    }
}
