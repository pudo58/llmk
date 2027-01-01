//! Ngôn ngữ của thông báo: `LLMK_LANG` chọn tiếng Việt hoặc tiếng Anh.

use std::process::Command;

/// stderr của `llmk` với các đối số `args`. `lang`: giá trị `LLMK_LANG`, `None` là để `scrub` đặt.
fn stderr(args: &[&str], lang: Option<&str>) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_llmk"));
    llmk_env::scrub(&mut cmd);
    if let Some(lang) = lang {
        cmd.env("LLMK_LANG", lang);
    }
    let out = cmd.args(args).output().unwrap();
    String::from_utf8(out.stderr).unwrap()
}

#[test]
fn messages_follow_llmk_lang() {
    let vi = stderr(&["khong-co-lenh-nay"], Some("vi"));
    assert!(vi.contains("lệnh không rõ: khong-co-lenh-nay"), "{vi}");
    let en = stderr(&["khong-co-lenh-nay"], Some("en"));
    assert!(en.contains("unknown command: khong-co-lenh-nay"), "{en}");
    assert!(!en.contains("lệnh"), "{en}");
    // Tên locale cũng được, không phân biệt hoa thường.
    assert_eq!(stderr(&["khong-co-lenh-nay"], Some("EN_us")), en);
}

#[test]
fn scrubbed_commands_speak_vietnamese() {
    // Test chạy binary đọc thông báo tiếng Việt, dù máy chạy test đặt ngôn ngữ nào.
    let kept = stderr(&["khong-co-lenh-nay"], None);
    assert_eq!(kept, stderr(&["khong-co-lenh-nay"], Some("vi")));
}

#[test]
fn help_is_translated_in_full() {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_llmk"));
    llmk_env::scrub(&mut cmd).env("LLMK_LANG", "en");
    let out = cmd.arg("--help").output().unwrap();
    let help = String::from_utf8(out.stdout).unwrap() + &String::from_utf8(out.stderr).unwrap();
    assert!(help.contains("llmk api --model MODEL"), "{help}");
    // Không còn chữ có dấu của tiếng Việt trong trợ giúp tiếng Anh.
    let viet = "ăâđêôơưàáảãạèéẻẽẹìíỉĩịòóỏõọùúủũụỳýỷỹỵ";
    let left: Vec<&str> = help
        .lines()
        .filter(|line| line.chars().any(|c| viet.contains(c)))
        .collect();
    assert!(left.is_empty(), "{left:?}");
}
