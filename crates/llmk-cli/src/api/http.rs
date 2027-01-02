//! Phần HTTP/1.1 vừa đủ cho API: đọc một yêu cầu, viết một câu trả lời rồi đóng kết nối.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

use llmk_consts::cli::api::{LOCAL_NAMES, MAX_BODY, MAX_HEAD, SOCKET_TIMEOUT};

pub(super) struct Request {
    pub method: String,
    /// Đường dẫn, đã bỏ phần sau `?`.
    pub path: String,
    headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// Lỗi trả cho bên gọi.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Refusal {
    pub status: u16,
    pub message: String,
    /// `error.code` của OpenAI.
    pub code: Option<&'static str>,
}

impl Refusal {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code: None,
        }
    }
}

/// Dùng chung một hạn cho mọi lần đọc, kể cả khi bên gửi nhỏ giọt từng byte.
struct Timed<'a> {
    stream: &'a TcpStream,
    end: Instant,
}

impl Read for Timed<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = self.end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left))?;
        self.stream.read(buf)
    }
}

fn body(reader: impl Read, length: usize, bytes: &mut Vec<u8>) -> Result<(), Refusal> {
    match reader.take(length as u64).read_to_end(bytes) {
        Ok(n) if n == length => Ok(()),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) =>
        {
            Err(Refusal::new(
                408,
                llmk_env::tr!("đọc yêu cầu quá lâu", "reading the request took too long"),
            ))
        }
        _ => Err(Refusal::new(
            400,
            llmk_env::tr!(
                "nội dung ngắn hơn Content-Length",
                "body is shorter than Content-Length"
            ),
        )),
    }
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    /// `None` khi bên gọi đóng kết nối mà chưa gửi gì.
    pub fn read(stream: &TcpStream) -> Result<Option<Self>, Refusal> {
        let _ = stream.set_write_timeout(Some(SOCKET_TIMEOUT));
        let mut reader = BufReader::new(Timed {
            stream,
            end: Instant::now() + SOCKET_TIMEOUT,
        });
        let mut request = match Self::head(&mut (&mut reader).take(MAX_HEAD as u64))? {
            Some(request) => request,
            None => return Ok(None),
        };
        if request.header("transfer-encoding").is_some() {
            return Err(Refusal::new(
                411,
                llmk_env::tr!(
                    "cần Content-Length, chưa nhận chunked",
                    "needs Content-Length, chunked is not accepted yet"
                ),
            ));
        }
        let length = match request.header("content-length") {
            Some(text) => text.parse::<usize>().map_err(|_| {
                Refusal::new(
                    400,
                    llmk_env::tr!("Content-Length không hợp lệ", "invalid Content-Length"),
                )
            })?,
            None => 0,
        };
        if length > MAX_BODY {
            return Err(Refusal::new(
                413,
                llmk_env::tr!("yêu cầu quá lớn", "request too large"),
            ));
        }
        if request
            .header("expect")
            .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"))
        {
            let mut out = stream;
            let _ = out.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        }
        body(reader, length, &mut request.body)?;
        Ok(Some(request))
    }

    fn head(reader: &mut impl BufRead) -> Result<Option<Self>, Refusal> {
        let mut line = |first: bool| -> Result<Option<String>, Refusal> {
            let mut raw = Vec::new();
            reader.read_until(b'\n', &mut raw).map_err(|_| {
                Refusal::new(
                    408,
                    llmk_env::tr!(
                        "đọc yêu cầu quá lâu hoặc bị đứt",
                        "reading the request took too long or the connection dropped"
                    ),
                )
            })?;
            if raw.is_empty() && first {
                return Ok(None);
            }
            if raw.pop() != Some(b'\n') {
                return Err(Refusal::new(
                    431,
                    llmk_env::tr!("header thiếu hoặc quá dài", "header incomplete or too long"),
                ));
            }
            if raw.last() == Some(&b'\r') {
                raw.pop();
            }
            String::from_utf8(raw).map(Some).map_err(|_| {
                Refusal::new(
                    400,
                    llmk_env::tr!("header không phải UTF-8", "header is not UTF-8"),
                )
            })
        };
        let Some(start) = line(true)? else {
            return Ok(None);
        };
        let mut words = start.split(' ');
        let (Some(method), Some(target), Some(version), None) =
            (words.next(), words.next(), words.next(), words.next())
        else {
            return Err(Refusal::new(
                400,
                llmk_env::tr!("dòng đầu không phải HTTP", "first line is not HTTP"),
            ));
        };
        if !version.starts_with("HTTP/1.") {
            return Err(Refusal::new(
                505,
                llmk_env::tr!("chỉ nhận HTTP/1.x", "only HTTP/1.x is accepted"),
            ));
        }
        let mut request = Self {
            method: method.into(),
            path: target.split('?').next().unwrap_or_default().into(),
            headers: Vec::new(),
            body: Vec::new(),
        };
        while let Some(text) = line(false)?.filter(|text| !text.is_empty()) {
            let (name, value) = text.split_once(':').ok_or_else(|| {
                Refusal::new(
                    400,
                    llmk_env::tr!("header thiếu dấu :", "header is missing a :"),
                )
            })?;
            request.headers.push((name.into(), value.trim().into()));
        }
        Ok(Some(request))
    }

    /// Chặn trang web lạ mở trong trình duyệt gọi vào máy: `Host` phải là tên của máy này, và
    /// `Origin`, nếu có, cũng vậy. Trả `Origin` được phép để trả lại cho trình duyệt.
    pub fn origin(&self) -> Result<Option<&str>, Refusal> {
        if !self.header("host").is_some_and(is_local) {
            return Err(Refusal::new(
                403,
                llmk_env::tr!("Host không phải máy này", "Host is not this machine"),
            ));
        }
        let Some(origin) = self.header("origin") else {
            return Ok(None);
        };
        let host = origin
            .strip_prefix("http://")
            .or_else(|| origin.strip_prefix("https://"));
        if host.is_some_and(is_local) {
            Ok(Some(origin))
        } else {
            Err(Refusal::new(
                403,
                llmk_env::tr!(
                    "chỉ nhận trang web chạy trên máy này",
                    "only web pages served from this machine are accepted"
                ),
            ))
        }
    }
}

/// `authority` là một tên trong `LOCAL_NAMES`, có thể kèm cổng.
fn is_local(authority: &str) -> bool {
    LOCAL_NAMES.iter().any(|name| {
        authority
            .get(..name.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(name))
            && match authority[name.len()..].strip_prefix(':') {
                Some(port) => port.bytes().all(|b| b.is_ascii_digit()),
                None => authority.len() == name.len(),
            }
    })
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Internal Server Error",
    }
}

/// Phần đầu câu trả lời. Không có `length` thì nội dung kéo dài tới khi đóng kết nối.
pub(super) fn head(status: u16, kind: &str, origin: Option<&str>, length: Option<usize>) -> String {
    let mut out = format!(
        "HTTP/1.1 {status} {}\r\nConnection: close\r\nCache-Control: no-store\r\n",
        reason(status)
    );
    if !kind.is_empty() {
        out.push_str(&format!("Content-Type: {kind}\r\n"));
    }
    if let Some(length) = length {
        out.push_str(&format!("Content-Length: {length}\r\n"));
    }
    if let Some(origin) = origin {
        out.push_str(&format!(
            "Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\n\
             Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
             Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        ));
    }
    out.push_str("\r\n");
    out
}

/// Phần đầu của trang chat. Trang chỉ được dùng file và API của chính máy chủ này, và không trang nào
/// khác nhúng được nó.
pub(super) fn page_head(kind: &str, length: usize) -> String {
    let mut out = head(200, &format!("{kind}; charset=utf-8"), None, Some(length));
    out.truncate(out.len() - 2);
    out.push_str(
        "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; \
         connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n\
         X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n\r\n",
    );
    out
}

pub(super) fn send(stream: &TcpStream, head: &str, body: &str) -> io::Result<()> {
    let mut out = stream;
    out.write_all(head.as_bytes())?;
    out.write_all(body.as_bytes())?;
    out.flush()
}

/// Bên gọi đã đóng kết nối. Yêu cầu đã đọc hết, nên nó không còn gì để gửi.
pub(super) fn is_gone(stream: &TcpStream) -> bool {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1)));
    match stream.peek(&mut [0]) {
        Ok(n) => n == 0,
        Err(err) => !matches!(
            err.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        ),
    }
}

/// Đóng sau khi bên gọi nhận đủ: Windows bỏ phần chưa gửi nếu còn dữ liệu đến mà chưa đọc.
pub(super) fn close(stream: &TcpStream) {
    let _ = stream.shutdown(Shutdown::Write);
    let end = Instant::now() + Duration::from_millis(200);
    let mut rest = Timed { stream, end }.take(MAX_BODY as u64);
    let _ = io::copy(&mut rest, &mut io::sink());
}

#[test]
fn body_grows_only_as_bytes_arrive() {
    let mut bytes = Vec::new();
    assert_eq!(
        body(&b"x"[..], MAX_BODY, &mut bytes).unwrap_err().status,
        400
    );
    assert!(bytes.capacity() < MAX_BODY);
    bytes.clear();
    body(&b"abcdef"[..], 3, &mut bytes).unwrap();
    assert_eq!(bytes, b"abc");
}

#[test]
fn expired_request_cannot_keep_reading() {
    let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.write_all(b"x").unwrap();
    let (stream, _) = listener.accept().unwrap();
    let timed = Timed {
        stream: &stream,
        end: Instant::now(),
    };
    assert_eq!(body(timed, 1, &mut Vec::new()).unwrap_err().status, 408);
}
