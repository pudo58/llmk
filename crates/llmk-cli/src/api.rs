//! `llmk api`: máy chủ HTTP theo API chat của OpenAI, chỉ nghe trên máy này.
//!
//! ```text
//! GET  /                        trang chat (`api/page/`)
//! GET  /v1/models
//! POST /v1/chat/completions     cả câu một lần, hoặc gửi dần khi `"stream": true`
//! POST /v1/chat/read_ahead      đọc trước câu đang gõ (`api/ahead.rs`)
//! GET  /health
//! ```
//!
//! Mỗi kết nối có một luồng lo phần HTTP. Luồng chính giữ model và làm lần lượt từng yêu cầu. Yêu cầu
//! nào cũng gửi cả hội thoại; phần đầu trùng với yêu cầu ngay trước thì không phải đọc lại
//! (`DecodeSession::run_next`). Bên gọi đóng kết nối thì lượt sinh dừng.
//! Xem `docs/API.md`.

use std::net::{Ipv4Addr, Ipv6Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{SystemTime, UNIX_EPOCH};

use llmk_consts::cli::api::{ALIVE_CHECK, MAX_CONNECTIONS};
use llmk_decoder::{DecodeSession, DecodeTiming, Finish, Watch};
use llmk_tok::{ChatMessage, Role, Thinking, Tokenizer};

use crate::args::Job;
use crate::error::Stop;
use crate::{serve, text};

mod ahead;
mod history;
mod http;
mod json;
mod reply;
mod request;
use history::History;
use http::{Refusal, Request};
use reply::{Reply, StopText, Usage};
use request::ChatRequest;
#[cfg(test)]
mod tests;

/// Điều luồng chính báo cho luồng của kết nối.
enum Event {
    /// Yêu cầu hợp lệ, bắt đầu đọc prompt.
    Started,
    Text {
        content: String,
        reasoning: String,
    },
    Done(Finish, Usage),
    /// Đọc trước xong: hội thoại dài bao nhiêu, và số token vừa đọc.
    Read(Usage, usize),
    Failed(Refusal),
}

struct Work {
    chat: ChatRequest,
    /// Chỉ đọc trước, không trả lời.
    ahead: bool,
    out: Sender<Event>,
    /// Bên gọi đã đi.
    gone: Arc<AtomicBool>,
}

/// Phần các luồng kết nối dùng chung.
struct Hub {
    model: String,
    ctx: u32,
    /// Tên card, hoặc `CPU`.
    device: String,
    created: u64,
    work: Sender<Work>,
    /// Số việc đã gửi mà luồng chính chưa nhận.
    waiting: AtomicUsize,
    open: AtomicUsize,
    served: AtomicUsize,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |t| t.as_secs())
}

pub(crate) fn api(mut job: Job, port: u16, thinking: Thinking) -> Result<(), Stop> {
    // Giữ cổng trước khi mở model: cổng bận thì báo ngay.
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map_err(|err| {
        Stop::Data(format!(
            "không mở được cổng {port} ({err}), hãy chọn cổng khác bằng --port"
        ))
    })?;
    let port = listener
        .local_addr()
        .map_err(|err| Stop::Data(err.to_string()))?
        .port();
    let mut session = serve::open_session(&mut job)?;
    let tok = llmk_tok::open(&job.model)?;
    // Model không có mẫu chat thì báo lúc mở, không đợi tới yêu cầu đầu.
    tok.thinking_boundary()?;
    session.set_scripts(tok.token_scripts());
    let (work, jobs) = mpsc::channel();
    let hub = Arc::new(Hub {
        model: job
            .model
            .file_stem()
            .map_or("llmk".into(), |name| name.to_string_lossy().into_owned()),
        ctx: job.ctx,
        device: session.card_name().unwrap_or_else(|| "CPU".into()),
        created: now(),
        work,
        waiting: AtomicUsize::new(0),
        open: AtomicUsize::new(0),
        served: AtomicUsize::new(0),
    });
    // `localhost` có thể là ::1 trước. Máy không có IPv6 thì thôi.
    let six = TcpListener::bind((Ipv6Addr::LOCALHOST, port)).ok();
    for listener in std::iter::once(listener).chain(six) {
        let hub = hub.clone();
        std::thread::spawn(move || accept(&listener, &hub));
    }
    println!("http://127.0.0.1:{port}/v1");
    eprintln!(
        "llmk: mở http://127.0.0.1:{port} trong trình duyệt để chat, Ctrl+C để dừng ({})",
        hub.model
    );
    session.share_machine();
    if let Some(path) = habit_path(&job.model) {
        session.learn(&path);
    }
    let mut settled = false;
    let mut history = History::default();
    while let Some(work) = serve::next_job(&jobs, &mut session, &mut settled)? {
        hub.waiting.fetch_sub(1, Ordering::Relaxed);
        let defaults = (job.ctx, thinking);
        answer(&mut session, &tok, &mut history, defaults, work, &hub);
        session.save_habit();
        if session.needs_reopen() {
            return Err(Stop::Data(
                "GPU hỏng sau lỗi đồng bộ, hãy chạy lại llmk api".into(),
            ));
        }
    }
    Ok(())
}

/// `MODEL.llmk-habit` cạnh model, hoặc nơi `LLMK_HABIT` chỉ. `None` khi `LLMK_HABIT=0`.
fn habit_path(model: &Path) -> Option<PathBuf> {
    match llmk_env::HABIT.os() {
        Some(value) if value == "0" => None,
        Some(value) if !value.is_empty() => Some(value.into()),
        _ => {
            let mut name = model.as_os_str().to_owned();
            name.push(".llmk-habit");
            Some(name.into())
        }
    }
}

/// Chạy một yêu cầu trên luồng chính. Lỗi báo cho bên gọi, máy chủ chạy tiếp.
fn answer(
    session: &mut DecodeSession,
    tok: &Tokenizer,
    history: &mut History,
    defaults: (u32, Thinking),
    work: Work,
    hub: &Hub,
) {
    let Work {
        chat,
        ahead,
        out,
        gone,
    } = work;
    if gone.load(Ordering::Relaxed) {
        return;
    }
    let done = if ahead {
        let stop = || gone.load(Ordering::Relaxed) || hub.waiting.load(Ordering::Relaxed) > 0;
        ahead::read(session, tok, history, defaults, &chat, &stop)
    } else {
        generate(session, tok, history, defaults, chat, &out, &gone)
    };
    // Bên gọi đã đi thì không ai nhận, bỏ qua.
    let _ = out.send(done.unwrap_or_else(Event::Failed));
}

/// Số token còn chỗ trong ngữ cảnh sau hội thoại dài `len`.
fn fits(len: usize, ctx: u32) -> Result<usize, Refusal> {
    let room = (ctx as usize).saturating_sub(len);
    if room == 0 {
        let mut refusal = Refusal::new(
            400,
            format!(
                "hội thoại dài {len} token, ngữ cảnh chỉ {ctx}; chạy lại llmk api với --ctx lớn hơn"
            ),
        );
        refusal.code = Some("context_length_exceeded");
        return Err(refusal);
    }
    Ok(room)
}

fn generate(
    session: &mut DecodeSession,
    tok: &Tokenizer,
    history: &mut History,
    (ctx, thinking): (u32, Thinking),
    chat: ChatRequest,
    out: &Sender<Event>,
    gone: &AtomicBool,
) -> Result<Event, Refusal> {
    let thinking = chat.thinking.unwrap_or(thinking);
    let messages: Vec<ChatMessage<'_>> = chat.messages.iter().map(|m| m.view()).collect();
    let bad = |err: llmk_tok::TokError| Refusal::new(400, err.to_string());
    let ids = tok.chat_messages(&messages, thinking).map_err(bad)?;
    let ids = history.adopt(tok, ids);
    let mark = tok.answer_start(&ids).map_err(bad)?;
    let room = fits(ids.len(), ctx)?;
    // Token cuối sinh ra không cần chỗ trong ngữ cảnh.
    let room = u32::try_from(room + 1).unwrap_or(u32::MAX);
    let max_new = chat.max_new.map_or(room, |n| n.min(room));
    let _ = out.send(Event::Started);
    let mut words = text::chat_answer(tok, thinking).map_err(bad)?;
    let mut stops = StopText::new(chat.stop);
    let mut broken = None;
    let mut token = |id| {
        let mut fresh = String::new();
        let more = match words.push(id, &mut fresh) {
            Ok(more) => more,
            Err(err) => {
                broken = Some(err);
                return false;
            }
        };
        let content = stops.push(&fresh);
        let reasoning = std::mem::take(&mut words.thinking);
        if !content.is_empty() || !reasoning.is_empty() {
            let _ = out.send(Event::Text { content, reasoning });
        }
        more && !stops.hit
    };
    let watch = Watch {
        stop: &|| gone.load(Ordering::Relaxed),
        token: &mut token,
    };
    let server = |why: String| Refusal::new(500, why);
    // Câu trả lời cũ không tính: chữ lẫn vào một lần rồi thì không được mở khoá cho lần sau.
    let asked = chat.messages.iter().filter(|m| m.role != Role::Assistant);
    let used = asked.fold(0, |all, m| all | llmk_tok::scripts(&m.content));
    let sampling = chat.choice.sampling(session.sampling(), used);
    let (all, timing) = session
        .run_next(&ids, mark, ctx, max_new, sampling, watch)
        .map_err(|err| server(err.to_string()))?;
    history.keep(all, ids.len());
    if let Some(err) = broken {
        return Err(server(err.to_string()));
    }
    let mut fresh = String::new();
    words
        .finish(&mut fresh)
        .map_err(|err| server(err.to_string()))?;
    let mut content = stops.push(&fresh);
    content.push_str(&stops.finish());
    let reasoning = std::mem::take(&mut words.thinking);
    if !content.is_empty() || !reasoning.is_empty() {
        let _ = out.send(Event::Text { content, reasoning });
    }
    // Lời khuyên tăng `--max-new` không dùng ở đây.
    let speed = DecodeTiming {
        finish: Finish::End,
        ..timing
    };
    eprintln!("llmk: {}", crate::auto::speed_line(&speed));
    let finish = if stops.hit {
        Finish::End
    } else {
        timing.finish
    };
    let usage = Usage {
        prompt: ids.len(),
        kept: timing.kept_tokens as usize,
        generated: timing.gen_tokens as usize,
    };
    Ok(Event::Done(finish, usage))
}

fn accept(listener: &TcpListener, hub: &Arc<Hub>) {
    for stream in listener.incoming() {
        let Ok(stream) = stream else {
            continue;
        };
        let mine = hub.clone();
        let busy = hub.open.fetch_add(1, Ordering::Relaxed) >= MAX_CONNECTIONS;
        let spawned = std::thread::Builder::new().spawn(move || {
            let _ = stream.set_nodelay(true);
            let served = if busy {
                Err(Refusal::new(503, "quá nhiều kết nối cùng lúc"))
            } else {
                handle(&stream, &mine)
            };
            if let Err(refusal) = served {
                refuse(&stream, &refusal, None);
            }
            http::close(&stream);
            mine.open.fetch_sub(1, Ordering::Relaxed);
        });
        // Không tạo được luồng thì closure đã bị huỷ và kết nối đóng theo.
        if spawned.is_err() {
            hub.open.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

fn send_json(stream: &TcpStream, status: u16, origin: Option<&str>, body: &str) {
    let kind = "application/json; charset=utf-8";
    let head = http::head(status, kind, origin, Some(body.len()));
    let _ = http::send(stream, &head, body);
}

fn refuse(stream: &TcpStream, refusal: &Refusal, origin: Option<&str>) {
    send_json(stream, refusal.status, origin, &reply::error(refusal));
}

/// Trả lời một kết nối. `Err` khi chưa gửi gì và bên gọi không được nhận header CORS.
fn handle(stream: &TcpStream, hub: &Hub) -> Result<(), Refusal> {
    let Some(request) = Request::read(stream)? else {
        return Ok(());
    };
    let origin = request.origin()?;
    let path = request.path.strip_prefix("/v1").unwrap_or(&request.path);
    let done = match (request.method.as_str(), path) {
        ("OPTIONS", _) => {
            let _ = http::send(stream, &http::head(204, "", origin, None), "");
            Ok(())
        }
        ("GET", "/models") => {
            let list = reply::models(&hub.model, hub.created, hub.ctx, &hub.device);
            send_json(stream, 200, origin, &list);
            Ok(())
        }
        ("GET", "/health") => {
            send_json(stream, 200, origin, r#"{"status":"ok"}"#);
            Ok(())
        }
        ("GET", "/" | "/page.css" | "/page.js") => {
            let (kind, body) = match path {
                "/" => ("text/html", include_str!("api/page/index.html")),
                "/page.css" => ("text/css", include_str!("api/page/page.css")),
                _ => ("text/javascript", include_str!("api/page/page.js")),
            };
            let _ = http::send(stream, &http::page_head(kind, body.len()), body);
            Ok(())
        }
        ("POST", "/chat/completions") => chat(stream, hub, &request, origin),
        ("POST", "/chat/read_ahead") => read_ahead(stream, hub, &request, origin),
        (
            _,
            "/models" | "/health" | "/" | "/page.css" | "/page.js" | "/chat/completions"
            | "/chat/read_ahead",
        ) => Err(Refusal::new(405, "đường dẫn này không nhận phương thức đó")),
        _ => Err(Refusal::new(404, format!("không có {}", request.path))),
    };
    if let Err(refusal) = done {
        refuse(stream, &refusal, origin);
    }
    Ok(())
}

fn stopped() -> Refusal {
    Refusal::new(503, "llmk đang dừng")
}

fn read_chat(request: &Request) -> Result<ChatRequest, Refusal> {
    let kind = request.header("content-type").unwrap_or_default();
    if !kind.trim_start().starts_with("application/json") {
        return Err(Refusal::new(415, "cần Content-Type: application/json"));
    }
    ChatRequest::parse(&request.body)
}

/// Giao một việc cho luồng chính. Trả nơi nhận tin và cờ báo bên gọi đã đi.
fn submit(
    hub: &Hub,
    chat: ChatRequest,
    ahead: bool,
) -> Result<(Receiver<Event>, Arc<AtomicBool>), Refusal> {
    let (out, events) = mpsc::channel();
    let gone = Arc::new(AtomicBool::new(false));
    let work = Work {
        chat,
        ahead,
        out,
        gone: gone.clone(),
    };
    // Tăng trước khi gửi: luồng chính trừ ngay khi nhận.
    hub.waiting.fetch_add(1, Ordering::Relaxed);
    hub.work.send(work).map_err(|_| stopped())?;
    Ok((events, gone))
}

/// `Err` khi chưa gửi gì cho bên gọi.
fn read_ahead(
    stream: &TcpStream,
    hub: &Hub,
    request: &Request,
    origin: Option<&str>,
) -> Result<(), Refusal> {
    let (events, gone) = submit(hub, read_chat(request)?, true)?;
    match wait(stream, &events, &gone) {
        Some(Event::Read(usage, read)) => {
            send_json(stream, 200, origin, &reply::read_ahead(usage, read));
            Ok(())
        }
        Some(Event::Failed(refusal)) => Err(refusal),
        _ if gone.load(Ordering::Relaxed) => Ok(()),
        _ => Err(stopped()),
    }
}

/// `Err` khi chưa gửi gì cho bên gọi.
fn chat(
    stream: &TcpStream,
    hub: &Hub,
    request: &Request,
    origin: Option<&str>,
) -> Result<(), Refusal> {
    let chat = read_chat(request)?;
    let (streamed, usage_wanted) = (chat.stream, chat.usage);
    let (events, gone) = submit(hub, chat, false)?;
    let reply = Reply {
        id: format!(
            "chatcmpl-{:x}-{}",
            hub.created,
            hub.served.fetch_add(1, Ordering::Relaxed)
        ),
        created: now(),
        model: &hub.model,
    };
    // `None`: bên gọi đã đi, hoặc luồng chính dừng giữa chừng.
    let next = || wait(stream, &events, &gone);
    let send = |body: &str, head: &str| {
        let sent = http::send(stream, head, body);
        if sent.is_err() {
            gone.store(true, Ordering::Relaxed);
        }
        sent.is_ok()
    };
    match next() {
        Some(Event::Failed(refusal)) => return Err(refusal),
        Some(_) => {}
        None if gone.load(Ordering::Relaxed) => return Ok(()),
        None => return Err(stopped()),
    }
    if streamed {
        let head = http::head(200, "text/event-stream; charset=utf-8", origin, None);
        let mut alive = send(&reply.first(), &head);
        while alive {
            alive = match next() {
                Some(Event::Text { content, reasoning }) => {
                    send(&reply.delta(&content, &reasoning), "")
                }
                Some(Event::Done(finish, usage)) => {
                    send(&reply.last(finish, usage_wanted.then_some(usage)), "");
                    false
                }
                Some(Event::Failed(refusal)) => {
                    send(&format!("data: {}\n\n", reply::error(&refusal)), "");
                    false
                }
                Some(Event::Started | Event::Read(..)) => true,
                None => false,
            };
        }
        return Ok(());
    }
    let (mut content, mut reasoning) = (String::new(), String::new());
    loop {
        match next() {
            Some(Event::Text {
                content: c,
                reasoning: r,
            }) => {
                content.push_str(&c);
                reasoning.push_str(&r);
            }
            Some(Event::Done(finish, usage)) => {
                let body = reply.whole(&content, &reasoning, finish, usage);
                send_json(stream, 200, origin, &body);
                return Ok(());
            }
            Some(Event::Failed(refusal)) => return Err(refusal),
            Some(Event::Started | Event::Read(..)) => {}
            None if gone.load(Ordering::Relaxed) => return Ok(()),
            None => return Err(stopped()),
        }
    }
}

/// Đợi tin kế từ luồng chính. Bên gọi đi mất thì bật `gone` để lượt sinh dừng.
fn wait(stream: &TcpStream, events: &Receiver<Event>, gone: &AtomicBool) -> Option<Event> {
    loop {
        match events.recv_timeout(ALIVE_CHECK) {
            Ok(event) => return Some(event),
            Err(RecvTimeoutError::Disconnected) => return None,
            Err(RecvTimeoutError::Timeout) if http::is_gone(stream) => {
                gone.store(true, Ordering::Relaxed);
                return None;
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}
