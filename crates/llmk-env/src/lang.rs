//! Ngôn ngữ của chữ in ra cho người dùng: tiếng Việt hoặc tiếng Anh.
//!
//! Mỗi câu viết hai lần ngay tại chỗ in, qua `tr!`, `text!`, `say!`, `show!`, `put!` hay `putln!`: tiếng Việt
//! trước, tiếng Anh sau, cùng placeholder và cùng thứ tự. Thư viện mặc định tiếng Việt, nên test không phụ
//! thuộc máy đang chạy. `main` của `llmk` gọi `choose_lang` một lần.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    Vi,
    En,
}

static CHOSEN: AtomicU8 = AtomicU8::new(0);

/// Ngôn ngữ đang dùng. Chưa ai chọn thì là tiếng Việt.
pub fn lang() -> Lang {
    match CHOSEN.load(Relaxed) {
        1 => Lang::En,
        _ => Lang::Vi,
    }
}

pub fn set_lang(lang: Lang) {
    CHOSEN.store(lang as u8, Relaxed);
}

/// Chọn theo `LLMK_LANG` (`vi` hoặc `en`). Không đặt thì theo hệ điều hành: tiếng Việt khi máy đặt tiếng Việt,
/// còn lại tiếng Anh.
pub fn choose_lang() -> Lang {
    let asked = crate::LANG.raw().and_then(|name| named(&name));
    let lang = asked.unwrap_or_else(system);
    set_lang(lang);
    lang
}

/// `vi`, `en`, hoặc tên locale như `vi_VN.UTF-8`.
fn named(name: &str) -> Option<Lang> {
    let name = name.trim().to_ascii_lowercase();
    match name.get(..2) {
        Some("vi") => Some(Lang::Vi),
        Some("en") => Some(Lang::En),
        _ => None,
    }
}

#[cfg(windows)]
fn system() -> Lang {
    /// Mã ngôn ngữ chính của tiếng Việt trong LANGID.
    const VIETNAMESE: u16 = 0x2a;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserDefaultUILanguage() -> u16;
    }
    // SAFETY: hàm không nhận tham số, chỉ đọc cấu hình của người dùng.
    let id = unsafe { GetUserDefaultUILanguage() };
    if id & 0x3ff == VIETNAMESE {
        Lang::Vi
    } else {
        Lang::En
    }
}

#[cfg(not(windows))]
fn system() -> Lang {
    let set = ["LC_ALL", "LC_MESSAGES", "LANG"]
        .into_iter()
        .filter_map(|name| std::env::var(name).ok())
        .find(|value| !value.is_empty());
    match set.as_deref().and_then(named) {
        Some(Lang::Vi) => Lang::Vi,
        _ => Lang::En,
    }
}

/// Chọn một trong hai giá trị theo ngôn ngữ: `tr!("tắt", "off")`.
#[macro_export]
macro_rules! tr {
    ($vi:expr, $en:expr $(,)?) => {
        match $crate::lang() {
            $crate::Lang::Vi => $vi,
            $crate::Lang::En => $en,
        }
    };
}

/// `format!` hai thứ tiếng: `text!("lớp {layer} thiếu", "layer {layer} is missing")`.
#[macro_export]
macro_rules! text {
    ($vi:literal, $en:literal $(, $($arg:tt)*)?) => {
        match $crate::lang() {
            $crate::Lang::Vi => ::std::format!($vi $(, $($arg)*)?),
            $crate::Lang::En => ::std::format!($en $(, $($arg)*)?),
        }
    };
}

/// `eprintln!` hai thứ tiếng.
#[macro_export]
macro_rules! say {
    ($vi:literal, $en:literal $(, $($arg:tt)*)?) => {
        match $crate::lang() {
            $crate::Lang::Vi => ::std::eprintln!($vi $(, $($arg)*)?),
            $crate::Lang::En => ::std::eprintln!($en $(, $($arg)*)?),
        }
    };
}

/// `println!` hai thứ tiếng.
#[macro_export]
macro_rules! show {
    ($vi:literal, $en:literal $(, $($arg:tt)*)?) => {
        match $crate::lang() {
            $crate::Lang::Vi => ::std::println!($vi $(, $($arg)*)?),
            $crate::Lang::En => ::std::println!($en $(, $($arg)*)?),
        }
    };
}

/// `write!` hai thứ tiếng.
#[macro_export]
macro_rules! put {
    ($dst:expr, $vi:literal, $en:literal $(, $($arg:tt)*)?) => {
        match $crate::lang() {
            $crate::Lang::Vi => ::std::write!($dst, $vi $(, $($arg)*)?),
            $crate::Lang::En => ::std::write!($dst, $en $(, $($arg)*)?),
        }
    };
}

/// `writeln!` hai thứ tiếng.
#[macro_export]
macro_rules! putln {
    ($dst:expr, $vi:literal, $en:literal $(, $($arg:tt)*)?) => {
        match $crate::lang() {
            $crate::Lang::Vi => ::std::writeln!($dst, $vi $(, $($arg)*)?),
            $crate::Lang::En => ::std::writeln!($dst, $en $(, $($arg)*)?),
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_pick_a_language() {
        assert_eq!(named("vi"), Some(Lang::Vi));
        assert_eq!(named(" VI_vn.UTF-8 "), Some(Lang::Vi));
        assert_eq!(named("en_US.UTF-8"), Some(Lang::En));
        assert_eq!(named("English"), Some(Lang::En));
        assert_eq!(named("zh_CN"), None);
        assert_eq!(named(""), None);
    }

    #[test]
    fn both_languages_get_the_same_arguments() {
        let layer = 3;
        // Thư viện mặc định tiếng Việt; test này không đổi ngôn ngữ của tiến trình.
        assert_eq!(lang(), Lang::Vi);
        let vi = crate::text!(
            "lớp {layer} thiếu {} expert",
            "layer {layer} lacks {} experts",
            2
        );
        assert_eq!(vi, "lớp 3 thiếu 2 expert");
        assert_eq!(crate::tr!("tắt", "off"), "tắt");
        let mut line = String::new();
        std::fmt::Write::write_fmt(&mut line, format_args!("{}", crate::tr!(1, 2))).unwrap();
        assert_eq!(line, "1");
    }
}
