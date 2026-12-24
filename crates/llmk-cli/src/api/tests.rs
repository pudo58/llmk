use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

use llmk_consts::tok::script;
use llmk_decoder::Sampling;
use llmk_tok::{Effort, Role};

use super::json::Json;
use super::reply::StopText;
use super::*;

#[test]
fn json_values_escapes_and_limits() {
    let text = r#" {"a": [1, -2.5e1, true, null, "x\"\\\/\b\f\n\r\t"], "b": {}, "a2": "\u1ec7\ud83d\ude42\ud83d!"} "#;
    let json = Json::parse(text).unwrap();
    let list = json.get("a").unwrap().items().unwrap();
    assert_eq!(list[0].count(), Some(1));
    assert_eq!(list[1], Json::Lit(-25.0, "-2.5e1".into()));
    assert_eq!(list[4].str(), Some("x\"\\/\x08\x0c\n\r\t"));
    assert_eq!(json.get("a2").unwrap().str(), Some("ệ🙂\u{fffd}!"));
    assert!(json.get("thiếu").is_none());
    assert_eq!(
        Json::parse(r#"{"k":1,"k":2,"n":null}"#).unwrap().get("k"),
        Some(&Json::Num(2.0))
    );
    assert!(Json::parse(r#"{"n":null}"#).unwrap().get("n").is_none());
    for bad in [
        "",
        "{",
        "[1,]",
        "{\"a\"}",
        "{a:1}",
        "01",
        "1.",
        "-",
        "1e",
        "tru",
        "\"a",
        "\"\\x\"",
        "\"\\u12\"",
        "\"\n\"",
        "1 2",
        "[1 2]",
        "1e999",
    ] {
        assert!(Json::parse(bad).is_err(), "{bad:?}");
    }
    let deep = |n: usize| "[".repeat(n) + &"]".repeat(n);
    assert!(Json::parse(&deep(64)).is_ok());
    assert!(Json::parse(&deep(100_000)).is_err());
    for (text, want) in [
        ("4294967295", Some(u32::MAX)),
        ("4294967296", None),
        ("-1", None),
        ("1.5", None),
    ] {
        assert_eq!(Json::parse(text).unwrap().count(), want, "{text}");
    }
}

fn parse(body: &str) -> Result<ChatRequest, String> {
    ChatRequest::parse(body.as_bytes()).map_err(|refusal| {
        assert_eq!(refusal.status, 400);
        refusal.message
    })
}

#[test]
fn sampling_fills_what_the_caller_left_out() {
    let model = Sampling {
        temperature: 0.9,
        top_p: 0.8,
        top_k: 30,
        seed: 0,
        lock: 0,
    };
    let read = |fields: &str| {
        let hi = r#""messages":[{"role":"user","content":"x"}]"#;
        let chat = parse(&format!("{{{hi}{fields}}}")).unwrap();
        chat.choice.sampling(model, 0)
    };
    // Không nói gì, hoặc nói 0, là luôn lấy token điểm cao nhất.
    assert_eq!(read(""), None);
    assert_eq!(read(r#","seed":5"#), None);
    assert_eq!(read(r#","temperature":null"#), None);
    assert_eq!(read(r#","temperature":0,"top_p":0.5"#), None);
    // Nhỏ hơn mọi số `f32` thì cũng là 0.
    assert_eq!(read(r#","temperature":1e-60"#), None);

    let how = |temperature, top_p, top_k, seed| {
        Some(Sampling {
            temperature,
            top_p,
            top_k,
            seed,
            lock: 0,
        })
    };
    let got = read(r#","temperature":0.5,"seed":5"#);
    assert_eq!(got, how(0.5, 0.8, 30, 5));
    assert_eq!(
        read(r#","top_p":0.5,"seed":-1"#),
        how(0.9, 0.5, 30, u64::MAX)
    );
    let got = read(r#","temperature":2,"top_p":1,"top_k":0,"seed":0"#);
    assert_eq!(got, how(2.0, 1.0, 0, 0));
    let free = || read(r#","temperature":1"#).unwrap().seed;
    assert_ne!(free(), free());

    // Khoá chữ viết: nhóm đã có trong hội thoại thì để ngỏ. Vẫn khoá khi không bật ngẫu nhiên.
    let lock = |used| {
        let hi = r#"{"language_lock":true,"messages":[{"role":"user","content":"x"}]}"#;
        let got = parse(hi).unwrap().choice.sampling(model, used).unwrap();
        assert_eq!(got.temperature, 0.0);
        !got.lock
    };
    assert_eq!(lock(0), 0);
    assert_eq!(lock(script::CYRILLIC), script::CYRILLIC);
    assert_eq!(lock(script::KANA), script::KANA | script::HAN);
}

#[test]
fn chat_requests_follow_the_openai_format() {
    let chat = parse(
        r#"{"model":"gì cũng được","temperature":0.7,"stream":true,"stream_options":{"include_usage":true},
            "max_tokens":9,"stop":["\n\n",""],"tools":[],"tool_choice":"auto","messages":[
            {"role":"developer","content":"S"},
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
            {"role":"assistant","content":null,"reasoning_content":"R","tool_calls":[]},
            {"role":"user","content":"c","name":"x"}]}"#,
    )
    .unwrap();
    let turns: Vec<_> = chat
        .messages
        .iter()
        .map(|m| (m.role, m.content.as_str(), m.reasoning.as_str()))
        .collect();
    assert_eq!(
        turns,
        [
            (Role::System, "S", ""),
            (Role::User, "ab", ""),
            (Role::Assistant, "", "R"),
            (Role::User, "c", ""),
        ]
    );
    assert!(chat.stream && chat.usage && chat.thinking.is_none());
    assert_eq!((chat.max_new, chat.stop), (Some(9), vec!["\n\n".into()]));

    let hi = r#""messages":[{"role":"user","content":"x"}]"#;
    let chat = parse(&format!("{{{hi}}}")).unwrap();
    assert!(!chat.stream && !chat.usage && chat.max_new.is_none() && chat.stop.is_empty());
    let chat = parse(&format!(
        r#"{{{hi},"max_tokens":9,"max_completion_tokens":5,"stop":"z"}}"#
    ));
    assert_eq!(chat.unwrap().max_new, Some(5));

    for (field, why) in [
        (r#""temperature":2.5"#, "temperature"),
        (r#""temperature":"cao""#, "temperature"),
        (r#""top_p":-0.1"#, "top_p"),
        (r#""top_k":1.5"#, "top_k"),
        (r#""seed":0.5"#, "seed"),
        (r#""language_lock":1"#, "language_lock"),
        (r#""tools":[{}]"#, "tools"),
        (r#""functions":[{}]"#, "tools"),
        (r#""n":2"#, "n = 1"),
        (r#""logprobs":true"#, "logprobs"),
        (
            r#""response_format":{"type":"json_object"}"#,
            "response_format",
        ),
        (r#""max_tokens":0"#, "max_tokens"),
        (r#""stop":[1]"#, "stop"),
        (r#""stream":"yes""#, "stream"),
        (r#""reasoning_effort":"cực đại""#, "reasoning_effort"),
        (r#""enable_thinking":1"#, "enable_thinking"),
    ] {
        let err = parse(&format!("{{{hi},{field}}}")).unwrap_err();
        assert!(err.contains(why), "{field}: {err}");
    }
    for messages in [
        "[]",
        r#""x""#,
        r#"[{"content":"x"}]"#,
        r#"[{"role":"user"}]"#,
        r#"[{"role":"function","content":"x"}]"#,
        r#"[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]"#,
        r#"[{"role":"assistant","tool_calls":[{}]}]"#,
    ] {
        assert!(
            parse(&format!(r#"{{"messages":{messages}}}"#)).is_err(),
            "{messages}"
        );
    }
    assert!(ChatRequest::parse(b"{\"messages\":\"\xff\"}").is_err());
}

#[test]
fn thinking_accepts_both_conventions() {
    let on = |effort| Some(Thinking::On(effort));
    for (field, want) in [
        (r#""reasoning_effort":"low""#, on(Effort::Low)),
        (r#""reasoning_effort":"medium""#, on(Effort::High)),
        (r#""reasoning_effort":"none""#, Some(Thinking::Off)),
        (r#""enable_thinking":true"#, on(Effort::High)),
        (
            r#""chat_template_kwargs":{"enable_thinking":false}"#,
            Some(Thinking::Off),
        ),
        (
            r#""chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"xhigh""#,
            on(Effort::XHigh),
        ),
        (r#""reasoning_effort":null"#, None),
    ] {
        let body = format!(r#"{{"messages":[{{"role":"user","content":"x"}}],{field}}}"#);
        assert_eq!(parse(&body).unwrap().thinking, want, "{field}");
    }
}

#[test]
fn stop_strings_cut_text_even_when_split_across_tokens() {
    let run = |stops: &[&str], pieces: &[&str]| {
        let mut stop = StopText::new(stops.iter().map(|s| s.to_string()).collect());
        let mut sent: Vec<String> = pieces.iter().map(|p| stop.push(p)).collect();
        sent.push(if stop.hit {
            String::new()
        } else {
            stop.finish()
        });
        (sent, stop.hit)
    };
    let own = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(run(&[], &["a", "b"]), (own(&["a", "b", ""]), false));
    assert_eq!(
        run(&["END"], &["xE", "N", "Dy", "z"]),
        (own(&["x", "", "", "", ""]), true)
    );
    // Phần giữ lại không thành chuỗi dừng thì phải gửi đủ.
    assert_eq!(
        run(&["END"], &["xE", "Nệ", "E"]),
        (own(&["x", "ENệ", "", "E"]), false)
    );
    // Chuỗi dừng xuất hiện sớm nhất thắng, không theo thứ tự trong danh sách.
    assert_eq!(run(&["b", "a"], &["xaby"]), (own(&["x", ""]), true));
}

/// Tokenizer byte với hai mảnh ghép "AB" (256) và thẻ kết thúc (257).
fn tiny_tokenizer(name: &str) -> Tokenizer {
    use llmk_consts::tok::{EOS, GPT2_BYTE, MERGES, MODEL, PRE, TOKEN_TYPE, TOKENS};
    use llmk_core::{OutValue, write_gguf};
    let mut tokens = vec![String::new(); 256];
    for (code, byte) in GPT2_BYTE.iter().enumerate() {
        if let Some(b) = byte {
            tokens[*b as usize] = char::from_u32(code as u32).unwrap().to_string();
        }
    }
    tokens.extend(["AB".into(), "<eos>".into()]);
    let mut kinds = vec![1; 257];
    kinds.push(3);
    let meta = [
        (MODEL.into(), OutValue::Str("gpt2".into())),
        (PRE.into(), OutValue::Str("qwen4".into())),
        (TOKENS.into(), OutValue::StrArray(tokens)),
        (TOKEN_TYPE.into(), OutValue::I32Array(kinds)),
        (MERGES.into(), OutValue::StrArray(vec!["A B".into()])),
        (EOS.into(), OutValue::U32(257)),
    ];
    let path = std::env::temp_dir().join(format!("llmk-api-{name}-{}.gguf", std::process::id()));
    std::fs::write(&path, write_gguf(&meta, &[]).unwrap()).unwrap();
    let tok = llmk_tok::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    tok
}

#[test]
fn an_old_answer_keeps_the_tokens_the_model_generated() {
    let tok = tiny_tokenizer("history");
    let mut history = History::default();
    let next = |answer: &[u32]| [&[1, 2][..], answer, &[257, 10, 7]].concat();
    // Chưa có gì để nhận.
    assert_eq!(history.adopt(&tok, next(&[256])), next(&[256]));
    // Model sinh "A", "B" rời; mã hoá lại chữ "AB" ra một token.
    history.keep(vec![1, 2, 65, 66, 257], 2);
    assert_eq!(history.adopt(&tok, next(&[256])), next(&[65, 66]));
    assert_eq!(history.adopt(&tok, next(&[65, 66])), next(&[65, 66]));
    // Chữ khác, prompt khác, hoặc câu bị dừng giữa chừng thì để nguyên.
    assert_eq!(history.adopt(&tok, next(&[256, 65])), next(&[256, 65]));
    let other = vec![1, 3, 256, 257, 7];
    assert_eq!(history.adopt(&tok, other.clone()), other);
    let mut stopped = History::default();
    stopped.keep(vec![1, 2, 65, 66], 2);
    assert_eq!(stopped.adopt(&tok, next(&[256])), next(&[256]));
    // Cuộc chat khác chen vào giữa thì vẫn nhận ra câu trả lời cũ hơn.
    history.keep(vec![9, 65, 66, 257], 1);
    assert_eq!(history.adopt(&tok, next(&[256])), next(&[65, 66]));
    assert_eq!(
        history.adopt(&tok, vec![9, 256, 257, 7]),
        [9, 65, 66, 257, 7]
    );
}

/// Một cặp socket: gửi `raw`, đóng chiều gửi, đọc hết câu trả lời.
pub(super) fn exchange(hub: &Arc<Hub>, raw: &[u8]) -> String {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let at = listener.local_addr().unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let (stream, _) = listener.accept().unwrap();
            if let Err(refusal) = handle(&stream, hub) {
                refuse(&stream, &refusal, None);
            }
            http::close(&stream);
        });
        let mut client = TcpStream::connect(at).unwrap();
        client.write_all(raw).unwrap();
        let mut got = String::new();
        client.read_to_string(&mut got).unwrap();
        got
    })
}

pub(super) fn hub() -> (Arc<Hub>, Receiver<Work>) {
    let (work, jobs) = mpsc::channel();
    let hub = Hub {
        model: "m\"x".into(),
        ctx: 9,
        device: "Card 4060".into(),
        created: 7,
        work,
        waiting: AtomicUsize::new(0),
        open: AtomicUsize::new(0),
        served: AtomicUsize::new(0),
    };
    (Arc::new(hub), jobs)
}

fn post(extra: &str, body: &str) -> Vec<u8> {
    post_to("/v1/chat/completions", extra, body)
}

pub(super) fn post_to(path: &str, extra: &str, body: &str) -> Vec<u8> {
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost:80\r\n{extra}Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

#[test]
fn routes_and_local_only_checks() {
    let (hub, _jobs) = hub();
    let get = |path: &str, headers: &str| {
        exchange(
            &hub,
            format!("GET {path} HTTP/1.1\r\n{headers}\r\n").as_bytes(),
        )
    };
    let ok = "Host: 127.0.0.1:8080\r\n";
    let models = get("/v1/models?x=1", ok);
    assert!(models.starts_with("HTTP/1.1 200 OK\r\n"), "{models}");
    let body = models.split_once("\r\n\r\n").unwrap().1;
    assert!(models.contains(&format!("Content-Length: {}\r\n", body.len())));
    let list = Json::parse(body).unwrap();
    let first = &list.get("data").unwrap().items().unwrap()[0];
    assert_eq!(first.get("id").unwrap().str(), Some("m\"x"));
    assert_eq!(first.get("max_model_len").unwrap().count(), Some(9));
    assert_eq!(first.get("device").unwrap().str(), Some("Card 4060"));
    assert!(!models.contains("Access-Control"));

    assert!(get("/health", ok).starts_with("HTTP/1.1 200"));
    assert!(get("/v1/chat/completions", ok).starts_with("HTTP/1.1 405"));
    assert!(get("/v1/nothing", ok).starts_with("HTTP/1.1 404"));
    let page = get(
        "/v1/models",
        "host: LocalHost\r\nOrigin: http://localhost:3000\r\n",
    );
    assert!(page.contains("Access-Control-Allow-Origin: http://localhost:3000\r\n"));
    for headers in [
        "",
        "Host: evil.example:8080\r\n",
        "Host: localhost.evil.example\r\n",
        "Host: localhost:80\r\nOrigin: https://evil.example\r\n",
        "Host: localhost:80\r\nOrigin: http://localhost.evil.example\r\n",
        "Host: localhost:80\r\nOrigin: null\r\n",
    ] {
        let got = get("/v1/models", headers);
        assert!(got.starts_with("HTTP/1.1 403"), "{headers:?}: {got}");
        assert!(!got.contains("Access-Control"), "{headers:?}");
    }
    let raw = b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://127.0.0.1:5173\r\n\r\n";
    let got = exchange(&hub, raw);
    assert!(got.starts_with("HTTP/1.1 204") && got.contains("Allow-Headers: Content-Type"));
}

#[test]
fn the_page_is_self_contained() {
    let (hub, _jobs) = hub();
    for (path, kind) in [
        ("/", "text/html"),
        ("/page.css", "text/css"),
        ("/page.js", "text/javascript"),
    ] {
        let raw = format!("GET {path} HTTP/1.1\r\nHost: localhost:8080\r\n\r\n");
        let got = exchange(&hub, raw.as_bytes());
        let (head, body) = got.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 200"), "{path}");
        assert!(head.contains(&format!("Content-Type: {kind}; charset=utf-8")));
        assert!(head.contains(&format!("Content-Length: {}\r\n", body.len())));
        assert!(head.contains("Content-Security-Policy: default-src 'none'"));
        // Không file nào ngoài máy, và chữ của model không bao giờ thành HTML.
        for bad in [
            "src=\"http",
            "href=\"http",
            "url(",
            "@import",
            "innerHTML",
            "insertAdjacent",
        ] {
            assert!(!body.contains(bad), "{path}: {bad}");
        }
    }
}

#[test]
fn broken_requests_get_an_error_not_a_hang() {
    let (hub, _jobs) = hub();
    for (raw, status) in [
        (&b"xin chao\r\n\r\n"[..], 400),
        (b"GET / HTTP/2.0\r\n\r\n", 505),
        (b"GET / HTTP/1.1\r\nkhong hai cham\r\n\r\n", 400),
        (
            b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: x\r\n\r\n",
            400,
        ),
        (
            b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999\r\n\r\n",
            413,
        ),
        (
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
            411,
        ),
    ] {
        let got = exchange(&hub, raw);
        assert!(got.starts_with(&format!("HTTP/1.1 {status} ")), "{got}");
        let body = got.split_once("\r\n\r\n").unwrap().1;
        assert!(Json::parse(body).unwrap().get("error").is_some());
    }
    let long = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(70 << 10));
    assert!(exchange(&hub, long.as_bytes()).starts_with("HTTP/1.1 431"));
    let json = "Content-Type: application/json\r\n";
    assert!(exchange(&hub, &post("", "{}")).starts_with("HTTP/1.1 415"));
    // PowerShell và curl hỏi trước khi gửi nội dung.
    let got = exchange(&hub, &post("Expect: 100-continue\r\n", "{}"));
    assert!(got.starts_with("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 415"));
    assert!(exchange(&hub, &post(json, "{}")).starts_with("HTTP/1.1 400"));
}

/// Luồng chính giả: trả sẵn các sự kiện cho từng yêu cầu.
pub(super) fn play(jobs: Receiver<Work>, events: impl Fn(&Work) -> Vec<Event> + Send + 'static) {
    std::thread::spawn(move || {
        for work in jobs {
            for event in events(&work) {
                let _ = work.out.send(event);
            }
        }
    });
}

#[test]
fn whole_and_streamed_answers_carry_the_same_text() {
    let (hub, jobs) = hub();
    let text = |content: &str, reasoning: &str| Event::Text {
        content: content.into(),
        reasoning: reasoning.into(),
    };
    play(jobs, move |_| {
        let usage = Usage {
            prompt: 5,
            kept: 4,
            generated: 3,
        };
        vec![
            Event::Started,
            text("", "nghĩ"),
            text("Hà\n", ""),
            text("\"Nội\"", ""),
            Event::Done(Finish::End, false, usage),
        ]
    });
    let json = "Content-Type: application/json; charset=utf-8\r\n";
    let hi = r#""messages":[{"role":"user","content":"x"}]"#;
    let got = exchange(&hub, &post(json, &format!("{{{hi}}}")));
    let body = Json::parse(got.split_once("\r\n\r\n").unwrap().1).unwrap();
    let choice = &body.get("choices").unwrap().items().unwrap()[0];
    let message = choice.get("message").unwrap();
    assert_eq!(message.get("content").unwrap().str(), Some("Hà\n\"Nội\""));
    assert_eq!(
        message.get("reasoning_content").unwrap().str(),
        Some("nghĩ")
    );
    assert_eq!(choice.get("finish_reason").unwrap().str(), Some("stop"));
    let total = body.get("usage").unwrap().get("total_tokens").unwrap();
    assert_eq!(total.count(), Some(8));
    let details = body.get("usage").unwrap().get("prompt_tokens_details");
    assert_eq!(
        details.unwrap().get("cached_tokens").unwrap().count(),
        Some(4)
    );

    let options = r#""stream":true,"stream_options":{"include_usage":true}"#;
    let got = exchange(&hub, &post(json, &format!("{{{hi},{options}}}")));
    assert!(got.contains("Content-Type: text/event-stream"));
    let mut lines: Vec<&str> = got
        .split_once("\r\n\r\n")
        .unwrap()
        .1
        .split("\n\n")
        .filter(|l| !l.is_empty())
        .map(|l| l.strip_prefix("data: ").unwrap())
        .collect();
    assert_eq!(lines.pop(), Some("[DONE]"));
    let chunks: Vec<Json> = lines.iter().map(|l| Json::parse(l).unwrap()).collect();
    let (mut content, mut ends) = (String::new(), Vec::new());
    for choice in chunks
        .iter()
        .filter_map(|c| c.get("choices")?.items()?.first())
    {
        let delta = choice.get("delta").unwrap();
        content += delta.get("content").and_then(Json::str).unwrap_or("");
        ends.extend(choice.get("finish_reason").and_then(Json::str));
    }
    assert_eq!((content.as_str(), ends), ("Hà\n\"Nội\"", vec!["stop"]));
    let usage = chunks.last().unwrap().get("usage").unwrap();
    assert_eq!(usage.get("completion_tokens").unwrap().count(), Some(3));
}

#[test]
fn failures_before_the_answer_keep_their_status() {
    let (hub, jobs) = hub();
    play(jobs, |_| {
        let mut refusal = Refusal::new(400, "dài quá");
        refusal.code = Some("context_length_exceeded");
        vec![Event::Failed(refusal)]
    });
    let json = "Content-Type: application/json\r\n";
    for stream in ["true", "false"] {
        let body = format!(r#"{{"stream":{stream},"messages":[{{"role":"user","content":"x"}}]}}"#);
        let got = exchange(&hub, &post(json, &body));
        assert!(got.starts_with("HTTP/1.1 400") && got.contains("context_length_exceeded"));
    }
}

#[test]
fn a_client_that_leaves_stops_its_request() {
    let (hub, jobs) = hub();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let at = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        handle(&stream, &hub)
    });
    let mut client = TcpStream::connect(at).unwrap();
    let body = r#"{"messages":[{"role":"user","content":"x"}]}"#;
    let json = "Content-Type: application/json\r\n";
    client.write_all(&post(json, body)).unwrap();
    let work = jobs.recv().unwrap();
    work.out.send(Event::Started).unwrap();
    assert!(!work.gone.load(Ordering::Relaxed));
    drop(client);
    assert_eq!(server.join().unwrap(), Ok(()));
    assert!(work.gone.load(Ordering::Relaxed));
}
