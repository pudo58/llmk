use super::*;
use crate::tests::{open_fixture, spm_meta};
use llmk_core::OutValue;

fn ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
    tok.encode(text, EncodeOptions::default()).unwrap()
}

/// Mảnh của từng ID, dấu cách viết `_`, byte thô viết hex.
fn show(tok: &Tokenizer, text: &str) -> Vec<String> {
    let name = |id: u32| match tok.token_type(id).unwrap() {
        BYTE => format!("{:02x}", tok.bytes(id)[0]),
        _ => String::from_utf8(tok.bytes(id).into())
            .unwrap()
            .replace(' ', "_"),
    };
    ids(tok, text).into_iter().map(name).collect()
}

#[test]
fn the_best_score_merges_first_and_ties_go_left() {
    let tok = open_fixture(&spm_meta(&[
        ("▁", -9.0),
        ("a", -9.0),
        ("b", -9.0),
        ("c", -9.0),
        ("ab", -2.0),
        ("bc", -1.0),
        ("▁a", -3.0),
        ("aa", -4.0),
        ("▁▁", -5.0),
    ]));
    // `bc` có điểm cao hơn `ab`, nên `a` ghép về bên trái.
    assert_eq!(show(&tok, "abc"), ["_a", "bc"]);
    assert_eq!(show(&tok, "ab"), ["_", "ab"]);
    // Hai `aa` bằng điểm: lấy bên trái. `_a` cao điểm hơn cả hai.
    assert_eq!(show(&tok, "baaa"), ["_", "b", "aa", "a"]);
    // Ký tự ngoài vocab thành byte. U+2581 là một với dấu cách.
    assert_eq!(show(&tok, "é"), ["_", "c3", "a9"]);
    assert_eq!(ids(&tok, "▁a"), ids(&tok, " a"));
    assert!(ids(&tok, "").is_empty());
    for text in ["abc", " a  b\n", "é▁"] {
        let back = tok.decode(&ids(&tok, text), DecodeOptions::default());
        assert_eq!(back.unwrap(), format!(" {text}").replace('▁', " "));
    }
}

#[test]
fn metadata_controls_the_leading_space_and_the_first_token() {
    let mut meta = spm_meta(&[("▁", -1.0), ("a", -2.0)]);
    let tok = open_fixture(&meta);
    assert_eq!(
        (crate::bos_id(&tok), crate::answer_lead(&tok)),
        (Some(1), " ")
    );
    assert_eq!(tok.eos_id(), 2);
    // Sau mỗi thẻ đặc biệt, đoạn chữ lại có dấu cách ở đầu.
    let all = EncodeOptions {
        special: SpecialPolicy::All,
        max_ids: None,
    };
    let [space, a] = ["▁", "a"].map(|s| tok.whole(s.replace('▁', " ").as_bytes()).unwrap());
    assert_eq!(tok.encode("a</s>a", all).unwrap(), [space, a, 2, space, a]);
    meta.push((SPACE_FIRST.into(), OutValue::Bool(false)));
    let tok = open_fixture(&meta);
    assert_eq!(crate::answer_lead(&tok), "");
    assert_eq!(show(&tok, "a"), ["a"]);
}
