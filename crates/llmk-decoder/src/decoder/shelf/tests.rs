use super::*;

#[test]
fn a_prompt_goes_where_it_loses_least() {
    // Đọc 10 token, mốc ở 4 (hết phần chung) và 8 (hết câu hỏi đã trả lời).
    let fed: Vec<u32> = (0..10).collect();
    let marks = [(4, false), (8, true)];
    let at = |prompt: &[u32]| fit(&fed, &marks, prompt);
    let kept = |kept, mark, loses| Fit { kept, mark, loses };
    let to = |n: usize, more: &[u32]| [&fed[..n], more].concat();
    // Nối tiếp ở cuối.
    assert_eq!(at(&to(10, &[77])), kept(10, None, false));
    // Câu trả lời bị viết lại (bỏ phần suy nghĩ): lùi về cuối câu hỏi, không mất gì đáng giữ.
    assert_eq!(at(&to(9, &[77])), kept(8, Some(1), false));
    // Câu hỏi khác trên cùng phần chung: lùi về 4 sẽ mất câu đã trả lời.
    assert_eq!(at(&to(6, &[77])), kept(4, Some(0), true));
    assert_eq!(at(&to(2, &[77])), Fit::default());
    // Prompt ngắn hơn phần đã đọc.
    assert_eq!(at(&to(8, &[])), kept(8, Some(1), false));
    assert_eq!(fit(&[], &[], &[1, 2]), Fit::default());
}
