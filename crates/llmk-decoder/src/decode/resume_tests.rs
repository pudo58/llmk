//! Giữ hội thoại trên model thật. Mặc định chạy CPU: mọi token đi từng bước nên phần giữ lại phải trùng
//! từng bit với đọc lại từ đầu. Có `LLMK_TEST_GPU` thì chạy card, và chỉ so từng bit khi chính sách
//! expert cố định (docs/D5.md).

use super::*;

fn prompt(len: usize) -> Vec<u32> {
    let ids: Vec<u32> = include_str!("../../../../ref/fixtures/d0/vi.txt")
        .split_whitespace()
        .map(|id| id.parse().unwrap())
        .collect();
    ids.into_iter().cycle().take(len).collect()
}

fn ctx() -> u32 {
    4096
}

struct Case {
    session: DecodeSession,
    gpu: bool,
}

impl Case {
    fn open() -> Self {
        let model = std::path::PathBuf::from(llmk_env::GGUF.os().unwrap());
        let gpu = llmk_env::TEST_GPU.on();
        let index = llmk_core::open(&model).unwrap();
        let state = crate::runtime_state_bytes(&index, ctx().into());
        let session =
            DecodeSession::open(&model, if gpu { 22 << 30 } else { 3 << 30 }, state, gpu).unwrap();
        Self { session, gpu }
    }

    /// Yêu cầu kế đọc lại từ đầu.
    fn forget(&mut self) {
        self.session.whole = false;
    }

    /// Trả token mới và số token được giữ.
    fn ask(&mut self, ids: &[u32], mark: usize, new: u32) -> (Vec<u32>, u32) {
        let watch = Watch {
            stop: &|| false,
            token: &mut |_| true,
        };
        let (all, timing) = self
            .session
            .run_next(ids, mark, ctx(), new, None, watch)
            .unwrap();
        assert_eq!(
            (timing.kept_tokens + timing.prefill_tokens) as usize,
            ids.len() - 1
        );
        (all[ids.len()..].to_vec(), timing.kept_tokens)
    }

    /// Logits sau khi nạp thêm `id`.
    fn logits(&mut self, id: u32) -> Vec<u32> {
        let row = self.session.dec.next_logits(id).unwrap();
        row.into_iter().map(f32::to_bits).collect()
    }
}

#[test]
#[ignore = "LLMK_GGUF, thêm LLMK_TEST_GPU để chạy card (docs/API.md)"]
fn resumed_turns_match_a_full_read() {
    check(40);
}

/// Câu trả lời đi qua mốc 2.048 vị trí (attention chuyển sang sparse), rồi lùi về trước mốc.
#[test]
#[ignore = "LLMK_GGUF, LLMK_TEST_GPU, chậm (docs/API.md)"]
fn resumed_turns_cross_the_sparse_boundary() {
    check(2030);
}

/// Đọc trước từng đoạn, sửa câu đang gõ, rồi hỏi: logits phải trùng với đọc một lần, và chỉ phải đọc lại từ
/// mốc gần nhất.
#[test]
#[ignore = "LLMK_GGUF, thêm LLMK_TEST_GPU để chạy card (docs/API.md)"]
fn reading_ahead_matches_a_full_read() {
    let ids = prompt(200);
    let mut case = Case::open();
    let ahead = |case: &mut Case, ids: &[u32], turn: usize, stop: &dyn Fn() -> bool| {
        let timing = case.session.read_ahead(ids, turn, ctx(), stop).unwrap();
        (timing.kept_tokens, timing.prefill_tokens)
    };
    let go = || false;
    let turn = 10;
    // Dán 100 token, gõ thêm từng ít một. Mốc nằm ở 10, 100 và 140.
    assert_eq!(ahead(&mut case, &ids[..100], turn, &go), (0, 100));
    assert_eq!(ahead(&mut case, &ids[..120], turn, &go), (100, 20));
    assert_eq!(ahead(&mut case, &ids[..140], turn, &go), (120, 20));
    assert_eq!(ahead(&mut case, &ids[..150], turn, &go), (140, 10));
    // Đã đọc hết, hoặc bị ngắt ngay: không đọc gì và không mất gì.
    assert_eq!(ahead(&mut case, &ids[..150], turn, &go), (150, 0));
    assert_eq!(ahead(&mut case, &ids, turn, &|| true), (150, 0));
    // Sửa ở token 145 thì lùi về 140, sửa ở 105 thì về 100, sửa ở 50 thì về đầu câu.
    let edited = |at: usize| [&ids[..at], &ids[at + 1..180]].concat();
    for (at, mark) in [(145, 140), (105, 100), (50, 10)] {
        let ids = edited(at);
        assert_eq!(ahead(&mut case, &ids, turn, &go).0, mark, "{at}");
    }
    // Câu gửi thật luôn dài hơn phần đọc trước: ít nhất là các thẻ mở lượt trả lời.
    let read = edited(50);
    let last = [&read[..], &ids[190..]].concat();
    let (_, kept) = case.ask(&last, last.len() - 1, 1);
    assert_eq!(kept as usize, read.len());
    let got = case.logits(7);
    if !case.gpu {
        case.forget();
        case.ask(&last, last.len() - 1, 1);
        assert!(case.logits(7) == got, "đọc trước lệch với đọc một lần");
    }
}

fn check(len: usize) {
    let base = prompt(len + 20);
    let (first, more) = base.split_at(len);
    let mark = first.len() - 2;
    let exact = |case: &Case| {
        !case.gpu
            || llmk_env::GPU_INSERT.raw().as_deref() == Some("0")
                && !llmk_env::PREFILL_GPU.on()
                && llmk_env::PREFILL_WARM.raw().as_deref() == Some("0")
    };
    let mut case = Case::open();
    let (answer, kept) = case.ask(first, mark, 24);
    assert_eq!((answer.len(), kept), (24, 0));

    // Nối tiếp đúng câu đã sinh: giữ mọi token đã nạp, tức trừ token cuối vừa sinh.
    let next = [first, &answer, more].concat();
    let (_, kept) = case.ask(&next, next.len() - 1, 1);
    assert_eq!(kept as usize, first.len() + answer.len() - 1);
    let straight = case.logits(7);

    // Câu trả lời bị đổi: quay về mốc. Mốc đặt ở lượt trước đã bị lượt này thay, nên phải hỏi lại.
    case.forget();
    let (again, _) = case.ask(first, mark, 24);
    if exact(&case) {
        assert_eq!(again, answer);
    }
    let edited = [&first[..mark], more].concat();
    let (_, kept) = case.ask(&edited, edited.len() - 1, 1);
    assert_eq!(kept as usize, mark);
    let back = case.logits(7);

    // Cùng cách chia lượt nhưng không sinh gì ở giữa: lùi về mốc không được để lại dấu vết.
    case.forget();
    case.ask(first, mark, 1);
    let (_, kept) = case.ask(&edited, edited.len() - 1, 1);
    assert_eq!(kept as usize, mark);
    let clean = case.logits(7);
    if exact(&case) {
        assert!(back == clean, "lùi về mốc lệch");
    }

    // Prompt không liên quan thì đọc từ đầu.
    let (_, kept) = case.ask(more, more.len() - 1, 1);
    assert_eq!(kept, 0);
    if !case.gpu {
        for (ids, got) in [(&next, straight), (&edited, back)] {
            case.forget();
            case.ask(ids, ids.len() - 1, 1);
            assert!(case.logits(7) == got, "lệch với đọc lại từ đầu");
        }
    }
}
