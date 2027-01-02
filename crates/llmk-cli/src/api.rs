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
//! Mỗi kết nối có một luồng lo phần HTTP. Luồng chính giữ model và cho các câu trả lời viết xen kẽ từng nhịp
//! (`Desk`). Yêu cầu nào cũng gửi cả hội thoại; phần đầu trùng với một cuộc chat trước thì không phải đọc lại
//! (`DecodeSession::open_talk`). Bên gọi đóng kết nối thì lượt sinh dừng.
//! Xem `docs/GUIDE.vi.md`.

use std::collections::VecDeque;
use std::net::{Ipv4Addr, Ipv6Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{SystemTime, UNIX_EPOCH};

use llmk_consts::cli::api::{ALIVE_CHECK, BEAT, BEAT_ALONE, MAX_CONNECTIONS, MAX_LIVE};
use llmk_decoder::{DecodeSession, Finish, Talks};
use llmk_tok::{Thinking, Tokenizer};

use crate::args::Job;
use crate::error::Stop;
use crate::serve;

mod ahead;
mod answer;
mod form;
mod history;
mod http;
mod json;
mod reply;
mod request;
mod tools;
use answer::Live;
use history::History;
use http::{Refusal, Request};
use reply::{Reply, Usage};
use request::ChatRequest;
use tools::Piece;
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
    /// Tên hay một đoạn tham số của lời gọi tool thứ mấy.
    Call(usize, Piece),
    /// `bool`: câu trả lời có gọi tool.
    Done(Finish, bool, Usage),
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
        Stop::Data(llmk_env::text!(
            "không mở được cổng {port} ({err}), hãy chọn cổng khác bằng --port",
            "cannot open port {port} ({err}), choose another port with --port"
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
    llmk_env::say!(
        "llmk: mở http://127.0.0.1:{port} trong trình duyệt để chat, Ctrl+C để dừng ({})",
        "llmk: open http://127.0.0.1:{port} in a browser to chat, Ctrl+C to stop ({})",
        hub.model
    );
    session.share_machine();
    if let Some(path) = beside(&job.model, llmk_env::HABIT.os(), ".llmk-habit") {
        session.learn(&path);
    }
    if let Some(dir) = beside(&job.model, llmk_env::BOOKS.os(), ".llmk-books") {
        session.keep_books(&dir, &job.model);
    }
    let mut settled = false;
    let mut desk = Desk {
        session,
        tok: &tok,
        history: History::default(),
        defaults: (job.ctx, thinking),
        hub: &hub,
        live: VecDeque::new(),
    };
    loop {
        if desk.live.is_empty() {
            desk.session.save_habit();
            match serve::next_job(&jobs, &mut desk.session, &mut settled)? {
                Some(work) => desk.take(work),
                None => return Ok(()),
            }
        }
        let most = if desk.session.can_alternate() {
            MAX_LIVE
        } else {
            1
        };
        while desk.live.len() < most
            && let Ok(work) = jobs.try_recv()
        {
            desk.take(work);
        }
        desk.beat();
        if desk.session.needs_reopen() {
            return Err(Stop::Data(
                llmk_env::tr!(
                    "GPU hỏng sau lỗi đồng bộ, hãy chạy lại llmk api",
                    "GPU failed after a sync error, run llmk api again"
                )
                .into(),
            ));
        }
    }
}

/// Việc của luồng chính: giữ model, và cho các câu trả lời đang viết chạy xen kẽ.
struct Desk<'a> {
    session: DecodeSession,
    tok: &'a Tokenizer,
    history: History,
    defaults: (u32, Thinking),
    hub: &'a Hub,
    /// Câu tới lượt viết ở đầu.
    live: VecDeque<Live<'a>>,
}

impl Desk<'_> {
    /// Nhận một việc. Lỗi báo cho bên gọi, máy chủ chạy tiếp.
    fn take(&mut self, work: Work) {
        self.hub.waiting.fetch_sub(1, Ordering::Relaxed);
        let Work {
            chat,
            ahead,
            out,
            gone,
        } = work;
        if gone.load(Ordering::Relaxed) {
            return;
        }
        // Bên gọi đã đi thì không ai nhận, bỏ qua.
        if ahead {
            let waiting = &self.hub.waiting;
            // Có câu đang viết thì không đọc trước: việc đó làm nó khựng lại.
            let busy = !self.live.is_empty();
            let stop =
                || busy || gone.load(Ordering::Relaxed) || waiting.load(Ordering::Relaxed) > 0;
            let read = ahead::read(
                &mut self.session,
                self.tok,
                &self.history,
                self.defaults,
                &chat,
                &stop,
            );
            let _ = out.send(read.unwrap_or_else(Event::Failed));
            return;
        }
        let back = out.clone();
        let live = Live::open(
            &mut self.session,
            self.tok,
            &self.history,
            self.defaults,
            chat,
            out,
            gone,
        );
        match live {
            // Câu mới viết trước: bên gọi đang đợi chữ đầu tiên.
            Ok(live) => self.live.push_front(live),
            Err(refusal) => {
                let _ = back.send(Event::Failed(refusal));
            }
        }
    }

    /// Cho câu ở đầu viết một nhịp rồi nhường lượt.
    fn beat(&mut self) {
        let Some(mut live) = self.live.pop_front() else {
            return;
        };
        let quota = if self.live.is_empty() {
            BEAT_ALONE
        } else {
            BEAT
        };
        let out = live.out();
        let done = match live.gone() {
            true => Ok(true),
            false => live.beat(&mut self.session, quota),
        };
        let last = match done {
            Ok(false) => return self.live.push_back(live),
            Ok(true) => live.close(&mut self.session, &mut self.history),
            Err(refusal) => {
                live.drop_talk(&mut self.session);
                Err(refusal)
            }
        };
        let _ = out.send(last.unwrap_or_else(Event::Failed));
    }
}

/// `MODEL` thêm đuôi `ext`, hoặc nơi biến môi trường chỉ. `None` khi biến là `0`.
fn beside(model: &Path, place: Option<std::ffi::OsString>, ext: &str) -> Option<PathBuf> {
    match place {
        Some(value) if value == "0" => None,
        Some(value) if !value.is_empty() => Some(value.into()),
        _ => {
            let mut name = model.as_os_str().to_owned();
            name.push(ext);
            Some(name.into())
        }
    }
}

/// Số token còn chỗ trong ngữ cảnh sau hội thoại dài `len`.
fn fits(len: usize, ctx: u32) -> Result<usize, Refusal> {
    let room = (ctx as usize).saturating_sub(len);
    if room == 0 {
        let mut refusal = Refusal::new(
            400,
            llmk_env::text!(
                "hội thoại dài {len} token, ngữ cảnh chỉ {ctx}; chạy lại llmk api với --ctx lớn hơn",
                "conversation is {len} tokens long, context is only {ctx}; run llmk api again with a larger --ctx"
            ),
        );
        refusal.code = Some("context_length_exceeded");
        return Err(refusal);
    }
    Ok(room)
}

/// Hai luồng IPv4 và IPv6 dùng chung hạn mức.
fn admit(open: &AtomicUsize) -> bool {
    open.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
        (n < MAX_CONNECTIONS).then_some(n + 1)
    })
    .is_ok()
}

#[test]
fn full_server_reserves_no_worker() {
    let open = AtomicUsize::new(MAX_CONNECTIONS - 1);
    assert!(admit(&open));
    assert!(!admit(&open));
    assert_eq!(open.load(Ordering::Relaxed), MAX_CONNECTIONS);
}

fn accept(listener: &TcpListener, hub: &Arc<Hub>) {
    for stream in listener.incoming() {
        let Ok(stream) = stream else {
            continue;
        };
        if !admit(&hub.open) {
            if stream.set_nonblocking(true).is_ok() {
                let busy = Refusal::new(
                    503,
                    llmk_env::tr!("quá nhiều kết nối cùng lúc", "too many connections at once"),
                );
                refuse(&stream, &busy, None);
            }
            continue;
        }
        let mine = hub.clone();
        let spawned = std::thread::Builder::new().spawn(move || {
            let _ = stream.set_nodelay(true);
            if let Err(refusal) = handle(&stream, &mine) {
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
        ) => Err(Refusal::new(
            405,
            llmk_env::tr!(
                "đường dẫn này không nhận phương thức đó",
                "this path does not accept that method"
            ),
        )),
        _ => Err(Refusal::new(
            404,
            llmk_env::text!("không có {}", "no such path: {}", request.path),
        )),
    };
    if let Err(refusal) = done {
        refuse(stream, &refusal, origin);
    }
    Ok(())
}

fn stopped() -> Refusal {
    Refusal::new(
        503,
        llmk_env::tr!("llmk đang dừng", "llmk is shutting down"),
    )
}

fn read_chat(request: &Request) -> Result<ChatRequest, Refusal> {
    let kind = request.header("content-type").unwrap_or_default();
    if !kind.trim_start().starts_with("application/json") {
        return Err(Refusal::new(
            415,
            llmk_env::tr!(
                "cần Content-Type: application/json",
                "needs Content-Type: application/json"
            ),
        ));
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
                Some(Event::Call(at, piece)) => send(&reply.call(at, &piece), ""),
                Some(Event::Done(finish, called, usage)) => {
                    let usage = usage_wanted.then_some(usage);
                    send(&reply.last(finish, called, usage), "");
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
    let mut calls: Vec<[String; 2]> = Vec::new();
    loop {
        match next() {
            Some(Event::Text {
                content: c,
                reasoning: r,
            }) => {
                content.push_str(&c);
                reasoning.push_str(&r);
            }
            Some(Event::Call(_, Piece::Open(name))) => calls.push([name, String::new()]),
            Some(Event::Call(_, Piece::Args(more))) => {
                if let Some([_, args]) = calls.last_mut() {
                    args.push_str(&more);
                }
            }
            Some(Event::Done(finish, _, usage)) => {
                let body = reply.whole(&content, &reasoning, &calls, finish, usage);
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
