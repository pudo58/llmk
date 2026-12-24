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

#[test]
fn the_shelf_drops_what_is_cheap_to_read_again() {
    // Mốc giữa chỉ giữ khi mất nó thì phải đọc lại nhiều.
    assert_eq!(worth(&[300, 330, 700]), [true, false, true]);
    assert_eq!(worth(&[300, 24_576, 27_000]), [true, true, true]);
    assert_eq!(worth(&[27_000]), [true]);
    // Tài liệu 400.000 token đáng giữ hơn chat ngắn vừa dùng, còn hai chat bằng nhau thì bỏ cuộc cũ.
    assert!(value(400_000, 5) > value(500, 0));
    assert!(value(500, 3) < value(500, 0));
    assert!(value(5_000, 30) < value(500, 0));
}
