use std::sync::atomic::Ordering;

use super::super::json::Json;
use super::super::tests::{exchange, hub, play, post_to};
use super::*;

#[test]
fn the_route_reads_without_answering() {
    let (hub, jobs) = hub();
    play(jobs, |work| {
        assert!(work.ahead);
        let usage = Usage {
            prompt: 50,
            kept: 30,
            generated: 0,
        };
        vec![Event::Read(usage, 12)]
    });
    let json = "Content-Type: application/json\r\n";
    let path = "/v1/chat/read_ahead";
    let got = exchange(
        &hub,
        &post_to(
            path,
            json,
            r#"{"messages":[{"role":"user","content":"x"}]}"#,
        ),
    );
    assert!(got.starts_with("HTTP/1.1 200"), "{got}");
    let body = Json::parse(got.split_once("\r\n\r\n").unwrap().1).unwrap();
    let number = |json: &Json, name| json.get(name).unwrap().count();
    assert_eq!(number(&body, "read_tokens"), Some(12));
    let usage = body.get("usage").unwrap();
    assert_eq!(number(usage, "prompt_tokens"), Some(50));
    // Luồng chính giả ở trên không nhận việc ra khỏi bộ đếm.
    assert_eq!(hub.waiting.load(Ordering::Relaxed), 1);
    assert!(exchange(&hub, &post_to(path, "", "{}")).starts_with("HTTP/1.1 415"));
    let get = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(exchange(&hub, get.as_bytes()).starts_with("HTTP/1.1 405"));
}

#[test]
fn only_finished_words_are_settled() {
    let cut = |text: &'static str| &text[..settled(text)];
    assert_eq!(cut(""), "");
    assert_eq!(cut("chà"), "");
    assert_eq!(cut("xin chà"), "xin");
    assert_eq!(cut("xin chào "), "xin chào");
    // Dấu câu gộp với các xuống dòng đứng sau nó, nên cả cụm khoảng trắng còn đổi được.
    assert_eq!(cut("một.\n\n  hai"), "một.");
    let han = "雨".repeat(100);
    assert_eq!(settled(&han), 84 * 3);
    let link = format!("xem {}", "a".repeat(80));
    assert_eq!(settled(&link), link.len() - 16);
}

/// Gõ dần từng ký tự: phần đọc trước ở mọi thời điểm phải nằm nguyên ở đầu prompt cuối cùng.
#[test]
#[ignore = "cần LLMK_QWEN4_GGUF, LLMK_QWEN36_GGUF hoặc cả hai"]
fn a_draft_is_always_a_prefix_of_what_is_sent() {
    let texts = [
        "Tóm tắt giúp mình tài liệu này.\n\n  Dòng thụt vào,  hai dấu cách.\nCâu 12345 cuối?",
        "\u{301}Dấu rời, rồi mã: `let x = a.b(1);`\r\n\r\n\t- mục 1\n\t- mục 2...\n",
        "你好，请帮我看看这段文字，谢谢你。\n今天天气很好",
    ];
    let files = [&llmk_env::QWEN4_GGUF, &llmk_env::QWEN36_GGUF].map(|var| var.os());
    assert!(files.iter().any(Option::is_some));
    for file in files.into_iter().flatten() {
        let tok = llmk_tok::open(std::path::PathBuf::from(file)).unwrap();
        for text in texts {
            let chat = |content| {
                vec![
                    ChatMessage::new(Role::System, "Hôm nay là thứ năm."),
                    ChatMessage::new(Role::User, "Chào"),
                    ChatMessage::new(Role::Assistant, "Chào bạn."),
                    ChatMessage::new(Role::User, content),
                ]
            };
            let sent = tok
                .chat_messages(&chat(text.trim()), Thinking::default(), &[])
                .unwrap();
            let turn = tok
                .last_turn(&sent[..tok.answer_start(&sent).unwrap() - 3])
                .unwrap();
            let mut best = 0;
            for (at, _) in text.char_indices() {
                let typed = text[..at].trim_start();
                let (now, same) = draft(&tok, chat(typed), Thinking::default(), &[]).unwrap();
                assert!(sent.starts_with(&now[..same]), "{typed:?}");
                // Lịch sử luôn được đọc trọn, kể cả khi chưa gõ gì.
                assert!(same > turn);
                best = best.max(same);
            }
            // Gõ xong thì chỉ còn từ cuối và các thẻ mở câu trả lời.
            assert!(sent.len() - best < 32, "{} {best}", sent.len());
        }
        let last = vec![ChatMessage::new(Role::Assistant, "x")];
        assert!(draft(&tok, last, Thinking::default(), &[]).is_err());
    }
}
