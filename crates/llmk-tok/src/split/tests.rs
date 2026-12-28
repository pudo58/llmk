use super::*;

#[test]
fn measured_boundaries() {
    let cases = include_str!("cases.tsv");
    assert_eq!(cases.lines().count(), 115);
    for (i, row) in cases.lines().enumerate() {
        let line = i + 1;
        let (hex, lengths) = row.split_once('\t').unwrap();
        let bytes = (0..hex.len())
            .step_by(2)
            .map(|j| u8::from_str_radix(&hex[j..j + 2], 16).unwrap())
            .collect();
        let text = String::from_utf8(bytes).unwrap();
        let mut parts = split(&text, true);
        let mut joined = String::new();
        for (j, len) in lengths.split_ascii_whitespace().enumerate() {
            let start = joined.len();
            let end = start + len.parse::<usize>().unwrap();
            let expected = &text[start..end];
            let actual = parts.next();
            assert_eq!(
                actual,
                Some(expected),
                "dòng {line}, {text:?}, đoạn {} cần {} byte, nhận {:?}",
                j + 1,
                expected.len(),
                actual.map(str::len)
            );
            joined.push_str(actual.unwrap());
        }
        assert_eq!(
            parts.next(),
            None,
            "dòng {line}, {text:?}, thừa đoạn {}",
            lengths.split_ascii_whitespace().count() + 1
        );
        assert_eq!(joined, text, "dòng {line}, {text:?}");
    }
}

#[test]
fn edge_cases() {
    // Đo bằng vocab có đủ chuỗi con và merge cho từng mẫu ở cả hai profile.
    let cases: &[(&str, &[&str])] = &[
        ("", &[]),
        (" ", &[" "]),
        ("     ", &["     "]),
        ("\r\n\r\n", &["\r\n\r\n"]),
        ("\r", &["\r"]),
        ("\0", &["\0"]),
        ("x\0!a", &["x", "\0!", "a"]),
        ("x\u{feff}!a", &["x", "\u{feff}!", "a"]),
        ("x\u{200b}!a", &["x", "\u{200b}!", "a"]),
        ("x\u{a0}!a", &["x", "\u{a0}", "!a"]),
        ("x\u{3000}!a", &["x", "\u{3000}", "!a"]),
        ("x\u{2028}!a", &["x", "\u{2028}", "!a"]),
        ("x\u{2028}a", &["x", "\u{2028}a"]),
        ("\u{301}ab", &["\u{301}ab"]),
        ("👩🏽‍💻", &["👩🏽‍💻"]),
        ("١٢٣²Ⅲ", &["١", "٢", "٣", "²", "Ⅲ"]),
        ("a  1", &["a", " ", " ", "1"]),
        ("\t!a", &["\t", "!a"]),
        ("!'sake", &["!'", "sake"]),
        ("a'SAKE", &["a", "'S", "AKE"]),
        ("a’really", &["a", "’really"]),
        ("a'Do", &["a", "'D", "o"]),
        ("a'Llo", &["a", "'Ll", "o"]),
        ("a'Vex", &["a", "'Ve", "x"]),
        ("a'Ta", &["a", "'T", "a"]),
        ("a'Ma", &["a", "'M", "a"]),
        ("a'rEad", &["a", "'rE", "ad"]),
    ];
    for &(text, expected) in cases {
        assert_eq!(split(text, true).collect::<Vec<_>>(), expected, "{text:?}");
    }
}

#[test]
fn long_runs() {
    for text in ["a".repeat(129), " ".repeat(129)] {
        assert!(split(&text, true).eq([text.as_str()]));
    }
    let text = format!("\r{}a", " ".repeat(129));
    assert!(split(&text, true).map(str::len).eq([1, 128, 2]));
}

#[test]
fn unicode_ranges_and_classes() {
    for (ranges, count) in [(LETTER_MARK, 724), (NUMBER, 137), (WHITE, 10)] {
        assert_eq!(ranges.len(), count);
        for &(lo, hi) in ranges {
            assert!(lo <= hi && hi <= 0x10ffff);
        }
        for pair in ranges.windows(2) {
            assert!(pair[0].1 + 1 < pair[1].0, "{pair:x?}");
        }
    }
    for (class, chars) in [
        (A, "Azệ\u{301}\u{903}\u{20dd}中𠀀"),
        (N, "09١²Ⅲ"),
        (R, "\r\n"),
        (W, " \t\x0b\x0c\u{85}\u{a0}\u{2028}\u{3000}"),
        (P, "!\0\x1c\x1d\x1e\x1f\u{feff}\u{200b}🙂"),
    ] {
        for c in chars.chars() {
            assert_eq!(class_of(c, true), class, "{c:?}");
        }
    }
    for c in '\0'..='\x7f' {
        let code = c as u32;
        assert_eq!(contains(LETTER_MARK, code), class_of(c, true) == A);
        assert_eq!(contains(NUMBER, code), class_of(c, true) == N);
        assert_eq!(contains(WHITE, code), matches!(class_of(c, true), R | W));
    }
}

#[test]
fn random_utf8_coverage() {
    let mut seed = 0x63c4_b3a1_u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize
    };
    let alphabet: Vec<_> = concat!(
        "aZ'srE09!?_’\0ếậĐư\u{301}\u{323}中文かな١Ⅲ🙂👩🏽\u{200d}💻",
        "  \t\r\n\x0b\x0c\u{85}\u{a0}\u{200b}\u{2028}\u{3000}"
    )
    .chars()
    .collect();
    for case in 0..10_000 {
        let text: String = (0..next() % 129)
            .map(|_| alphabet[next() % alphabet.len()])
            .collect();
        let mut pos = 0;
        for part in split(&text, true) {
            assert!(!part.is_empty(), "mẫu {case}, {text:?}");
            let end = pos + part.len();
            assert!(text.is_char_boundary(end), "mẫu {case}, {text:?}");
            assert_eq!(part, &text[pos..end], "mẫu {case}, {text:?}");
            assert_eq!(part.as_ptr(), text[pos..].as_ptr());
            pos = end;
        }
        assert_eq!(pos, text.len(), "mẫu {case}, {text:?}");
    }
}

#[test]
fn marks_leave_the_letters_for_qwen2() {
    // `e` + U+0301: hai đoạn khi dấu không phải là chữ; dấu đứng trước chữ thì đi cùng chữ đó.
    let parts = |marks| split("xe\u{301}m a\u{301} \u{301}", marks).collect::<Vec<_>>();
    assert_eq!(parts(true), ["xe\u{301}m", " a\u{301}", " \u{301}"]);
    assert_eq!(
        parts(false),
        ["xe", "\u{301}m", " a", "\u{301}", " \u{301}"]
    );
    // Chữ dựng sẵn không đổi.
    assert_eq!(split("xém", false).collect::<Vec<_>>(), ["xém"]);
}

#[test]
fn llama3_groups_up_to_three_digits() {
    let parts = |text| split(text, false).digits(3).collect::<Vec<_>>();
    assert_eq!(
        parts("a1234567 12.5"),
        ["a", "123", "456", "7", " ", "12", ".", "5"]
    );
    assert_eq!(parts("\u{663}\u{664}5x"), ["\u{663}\u{664}5", "x"]);
    assert_eq!(split("1234", false).count(), 4);
}
