//! Giữ hội thoại trên model thật. Mặc định chạy CPU: mọi token đi từng bước nên phần giữ lại phải trùng
//! từng bit với đọc lại từ đầu. Có `LLMK_TEST_GPU` thì chạy card, và chỉ so từng bit khi chính sách
//! expert cố định. Thêm `LLMK_LONG_CTX=1` thì cả bộ này chạy theo đường chuỗi dài.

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
        let state = crate::runtime_state_bytes(&index, ctx().into(), false);
        let session =
            DecodeSession::open(&model, if gpu { 22 << 30 } else { 3 << 30 }, state, gpu).unwrap();
        Self { session, gpu }
    }

    /// Chính sách expert cố định nên hai lần chạy phải trùng bit.
    fn exact(&self) -> bool {
        !self.gpu
            || llmk_env::GPU_INSERT.raw().as_deref() == Some("0")
                && !llmk_env::PREFILL_GPU.on()
                && llmk_env::PREFILL_WARM.raw().as_deref() == Some("0")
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
            mold: None,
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
#[ignore = "LLMK_GGUF, thêm LLMK_TEST_GPU để chạy card"]
fn resumed_turns_match_a_full_read() {
    check(40);
}

/// Câu trả lời đi qua mốc 2.048 vị trí (attention chuyển sang sparse), rồi lùi về trước mốc.
#[test]
#[ignore = "LLMK_GGUF, LLMK_TEST_GPU, chậm"]
fn resumed_turns_cross_the_sparse_boundary() {
    check(2030);
}

/// Đọc trước từng đoạn, sửa câu đang gõ, rồi hỏi: logits phải trùng với đọc một lần, và chỉ phải đọc lại từ
/// mốc gần nhất.
#[test]
#[ignore = "LLMK_GGUF, thêm LLMK_TEST_GPU để chạy card"]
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

/// Model không có thinking: cả prompt là câu hỏi, mốc nằm trước token cuối. Hỏi lại đúng câu đó thì không phải
/// đọc gì.
#[test]
#[ignore = "LLMK_GGUF, thêm LLMK_TEST_GPU để chạy card"]
fn a_repeated_question_is_read_once() {
    // Mọi model đang hỗ trợ có hơn 32.000 token.
    let ids: Vec<u32> = prompt(60).iter().map(|id| id % 32_000).collect();
    let mut case = Case::open();
    let (first, kept) = case.ask(&ids, ids.len(), 8);
    assert_eq!(kept, 0);
    let (again, kept) = case.ask(&ids, ids.len(), 8);
    assert_eq!(kept as usize, ids.len() - 1);
    if case.exact() {
        assert_eq!(again, first);
    }
}

/// Hai cuộc chat xen kẽ, một cuộc mới chung phần đầu, rồi quay lại từng cuộc: lần nào cũng giữ được phần đã
/// đọc, và logits trùng với đọc một mạch. Máy thiếu RAM thì các cuộc ngắn bị bỏ.
#[test]
#[ignore = "LLMK_GGUF, thêm LLMK_TEST_GPU để chạy card"]
fn conversations_survive_each_other() {
    let ids = prompt(400);
    let head = &ids[..PREFIX_MIN];
    let talk = |from: usize| [head, &ids[from..from + 20]].concat();
    let mut case = Case::open();
    let ask = |case: &mut Case, ids: &[u32]| {
        let marks = Marks {
            prefix: PREFIX_MIN,
            question: ids.len() - 2,
        };
        let mut talk = (case.session)
            .open_talk(ids, marks, ctx(), 8, None, &|| false)
            .unwrap();
        let watch = Watch {
            stop: &|| false,
            token: &mut |_| true,
            mold: None,
        };
        assert!(case.session.write(&mut talk, watch, u32::MAX).unwrap());
        let (all, timing) = case.session.close(talk).unwrap();
        (all, timing.kept_tokens as usize)
    };
    case.session.dec.shelf.free_ram = Some(u64::MAX);
    let (a, kept) = ask(&mut case, &talk(300));
    assert_eq!(kept, 0);
    // Cuộc thứ hai chung phần đầu: sao từ mốc, không đụng cuộc thứ nhất.
    let (b, kept) = ask(&mut case, &talk(330));
    assert_eq!(kept, PREFIX_MIN);
    // Cuộc không chung gì.
    let odd = &ids[350..390];
    let (c, kept) = ask(&mut case, odd);
    assert_eq!(kept, 0);
    // Quay lại từng cuộc: giữ mọi token trừ token cuối vừa sinh.
    for old in [&a, &b, &c, &a] {
        let next = [&old[..], &ids[5..9]].concat();
        let (_, kept) = ask(&mut case, &next);
        assert!(kept >= old.len() - 1, "{kept} {}", old.len());
    }
    let next = [&b[..], &ids[5..9]].concat();
    let (all, kept) = ask(&mut case, &next);
    assert!(kept >= b.len() - 1);
    // CPU: chuỗi đã qua cất, sao và lấy lại cho đúng logits của chuỗi đọc một mạch.
    if !case.gpu {
        let got = case.logits(7);
        case.session.dec.shelf.clear(true);
        case.forget();
        let fed = &all[..all.len() - 1];
        assert_eq!(case.ask(fed, fed.len() - 1, 1).1, 0);
        assert!(case.logits(7) == got, "lệch với đọc một mạch");
    }
    case.session.dec.shelf.free_ram = Some(0);
    ask(&mut case, odd);
    assert!(case.session.dec.shelf.is_empty());
    let next = [&a[..], &ids[5..9]].concat();
    assert_eq!(ask(&mut case, &next).1, 0);
}

/// Hai câu trả lời viết xen kẽ từng nhịp phải giống hệt khi viết riêng từng câu.
#[test]
#[ignore = "LLMK_GGUF, thêm LLMK_TEST_GPU để chạy card"]
fn interleaved_answers_match_answers_written_alone() {
    let ids = prompt(400);
    let prompts = [&ids[..60], &ids[100..140], &ids[200..290]];
    let mut case = Case::open();
    let exact = case.exact();
    let marks = |ids: &[u32]| Marks {
        prefix: 0,
        question: ids.len() - 2,
    };
    let mut alone = Vec::new();
    for ids in prompts {
        case.session.dec.shelf.clear(true);
        case.forget();
        alone.push(case.ask(ids, ids.len() - 2, 30).0);
    }
    case.session.dec.shelf.clear(true);
    case.forget();
    let mut talks: Vec<_> = prompts
        .iter()
        .map(|ids| {
            let open = (case.session).open_talk(ids, marks(ids), ctx(), 30, None, &|| false);
            (open.unwrap(), false)
        })
        .collect();
    while talks.iter().any(|(_, done)| !done) {
        for (talk, done) in &mut talks {
            let watch = Watch {
                stop: &|| false,
                token: &mut |_| true,
                mold: None,
            };
            *done = case.session.write(talk, watch, 7).unwrap();
        }
    }
    for (i, (talk, _)) in talks.into_iter().enumerate() {
        let (all, timing) = case.session.close(talk).unwrap();
        assert_eq!(timing.gen_tokens, 30);
        if exact {
            assert_eq!(all[prompts[i].len()..], alone[i], "câu {i}");
        }
    }
}

/// CPU nghẽn giữa câu trả lời (`LLMK_RELAY_STALL`): chuỗi lùi về cuối câu hỏi rồi viết tiếp đúng câu đó,
/// và tiếp sức chạy lại sau một lúc. Nghẽn muộn thì phần nạp lại đi theo lô, làm tròn khác từng token,
/// nên chỉ so từng bit khi nghẽn ở vài lượt đầu.
#[test]
#[ignore = "LLMK_GGUF, LLMK_TEST_GPU, LLMK_RELAY_STALL=5"]
fn a_stalled_answer_recovers() {
    let Some(stall) = llmk_env::RELAY_STALL.parse::<u64>() else {
        return;
    };
    let ids = prompt(300);
    let mut case = Case::open();
    let stalled = case.ask(&ids, ids.len() - 2, 250).0;
    let (resting, ran) = crate::decoder::relay_state(&case.session.dec).unwrap();
    assert!(!resting && ran > stall, "tiếp sức chưa chạy lại: {ran}");
    let after = case.logits(7);
    case.session.dec.shelf.clear(true);
    case.forget();
    let smooth = case.ask(&ids, ids.len() - 2, 250).0;
    if case.exact() && stall <= 5 {
        assert_eq!(stalled, smooth);
        assert!(after == case.logits(7), "lệch với khi không nghẽn");
    }
}

/// Vài token nối tiếp đi theo lô tiếp sức (`FEW_LOT`) phải cho đúng logits của nạp từng token. Lúc nào
/// cũng đòi đường lô chạy thật; chỉ so từng bit khi expert trên card không đổi.
#[test]
#[ignore = "LLMK_GGUF, LLMK_TEST_GPU"]
fn a_short_follow_up_reads_in_lots() {
    if !llmk_env::TEST_GPU.on() || llmk_env::LONG_CTX.is_set() {
        return;
    }
    let base = prompt(80);
    let (first, more) = base.split_at(60);
    let mut case = Case::open();
    let relays = |case: &Case| crate::decoder::relay_state(&case.session.dec).unwrap().1;
    let (answer, _) = case.ask(first, first.len() - 2, 8);
    let next = [first, &answer[..], more].concat();
    // 20 token nối tiếp là ba lô, rồi một bước sinh token.
    let before = relays(&case);
    let (_, kept) = case.ask(&next, next.len() - 1, 1);
    assert_eq!(kept as usize, first.len() + answer.len() - 1);
    let ran = relays(&case) - before;
    assert!(
        (1..=4).contains(&ran),
        "nối tiếp không đi theo lô: {ran} lượt"
    );
    let lots = case.logits(7);

    case.session.dec.shelf.clear(true);
    case.forget();
    let (again, _) = case.ask(first, first.len() - 2, 8);
    let seen = case.session.dec.tokens_seen() as usize;
    for &id in &next[seen..] {
        case.session.dec.step_token(id, false).unwrap();
    }
    let steps = case.logits(7);
    case.forget();
    if case.exact() {
        assert_eq!(again, answer);
        assert!(lots == steps, "lô lệch với từng token");
    }
}

fn check(len: usize) {
    let base = prompt(len + 20);
    let (first, more) = base.split_at(len);
    let mark = first.len() - 2;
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
    if case.exact() {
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
    if case.exact() {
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

/// Đọc tài liệu, tắt phiên, mở phiên mới: phần đã đọc lấy lại từ đĩa, và logits trùng từng bit với khi còn
/// trong RAM. Chạy với `LLMK_LONG_CTX=1` vì chỉ chuỗi dài mới được lưu.
#[test]
#[ignore = "LLMK_GGUF, LLMK_TEST_GPU, LLMK_LONG_CTX=1"]
fn a_document_survives_a_restart() {
    if !llmk_env::TEST_GPU.on() || !llmk_env::LONG_CTX.is_set() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("llmk-books-{}", std::process::id()));
    let model = std::path::PathBuf::from(llmk_env::GGUF.os().unwrap());
    let doc = prompt(300);
    let ask = |more: &[u32]| [&doc[..], more].concat();
    let (first, second) = (ask(&[11, 12, 13, 14]), ask(&[21, 22, 23]));
    let open = || {
        let mut case = Case::open();
        case.session.keep_books(&dir, &model);
        case.session.books.as_mut().unwrap().lower(100, 100);
        case
    };
    // Lần đầu đọc hết, rồi hỏi câu khác khi tài liệu còn trong RAM.
    let mut case = open();
    let (_, kept) = case.ask(&first, doc.len(), 6);
    assert_eq!(kept, 0);
    let (_, kept) = case.ask(&second, second.len() - 1, 1);
    assert_eq!(kept as usize, doc.len());
    let want = case.logits(7);
    drop(case);
    let files = || std::fs::read_dir(&dir).unwrap().count();
    assert_eq!(files(), 1);

    let mut case = open();
    let (_, kept) = case.ask(&second, second.len() - 1, 1);
    assert_eq!(kept as usize, doc.len(), "phải lấy từ đĩa");
    let got = case.logits(7);
    if case.exact() {
        assert!(got == want, "chuỗi lấy từ đĩa lệch với chuỗi trong RAM");
    }
    drop(case);

    // File hỏng thì bỏ và đọc lại, không trả lời sai.
    let path = std::fs::read_dir(&dir)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let mut bytes = std::fs::read(&path).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    let mut case = open();
    let (_, kept) = case.ask(&second, second.len() - 1, 1);
    assert_eq!(kept, 0);
    drop(case);
    std::fs::remove_dir_all(&dir).unwrap();
}
