//! Tài liệu dài đã đọc, lưu trên đĩa: lần sau gặp lại, kể cả sau khi tắt llmk, thì nạp vào RAM thay vì đọc lại.
//!
//! Mỗi file giữ token, K/V, khoá indexer và trạng thái ở vài mốc (`exp::Volume`). File chỉ dùng cho đúng file
//! model đã tạo ra nó, và chỉ khi mọi token trước mốc trùng với prompt.
//!
//! Bố cục: `[đầu file HEAD byte][các khối lớn][phần nhỏ: mã kiểm của từng khối, rồi Volume::meta]`. Đầu file ghi
//! sau cùng, vào file tạm rồi mới đổi tên.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use super::shelf::Parked;
use super::*;
use crate::exp::{TurnMark, Volume};
use llmk_consts::decoder::decode::TURN_MARKS;
use llmk_consts::decoder::decode::books::{
    GAIN, HEAD, LEAST, MAGIC, MOST, PIECE, READERS, SPARE, STALE, VERSION,
};

/// Trộn từng 8 byte vào bốn dòng chạy song song. Để phát hiện file hỏng và so nhanh, không chống giả mạo.
fn digest(bytes: &[u8]) -> u64 {
    let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    let mut lanes = [1u64, 2, 3, 4];
    let (blocks, tail) = bytes.as_chunks::<32>();
    for block in blocks {
        for (lane, word) in lanes.iter_mut().zip(block.as_chunks::<8>().0) {
            *lane = mix(*lane, u64::from_le_bytes(*word));
        }
    }
    let mut sum = lanes.into_iter().fold(bytes.len() as u64, mix);
    for &byte in tail {
        sum = mix(sum, u64::from(byte));
    }
    mix(sum, sum >> 32)
}

/// Mã của phần đầu một chuỗi token, dài thêm được.
#[derive(Clone, Copy)]
struct Trail(u64);

impl Trail {
    fn walk(self, tokens: &[u32]) -> Self {
        let step = |h: u64, &t: &u32| {
            (h ^ u64::from(t))
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left(29)
        };
        Self(tokens.iter().fold(self.0, step))
    }
}

/// Mã của `tokens[..at]` với từng `at` tăng dần.
fn trails(tokens: &[u32], at: impl Iterator<Item = usize>) -> Vec<(usize, u64)> {
    let (mut trail, mut done) = (Trail(0), 0);
    at.take_while(|&at| at <= tokens.len())
        .map(|at| {
            trail = trail.walk(&tokens[done..at]);
            done = at;
            (at, trail.0)
        })
        .collect()
}

/// Phần đầu của một file.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Head {
    model: u64,
    /// Các khối lớn nằm ở `HEAD..small`, phần nhỏ ở `small..small + small_bytes`.
    small: u64,
    small_bytes: u64,
    small_sum: u64,
    /// (số token trước mốc, mã của chúng), tăng dần.
    marks: Vec<(usize, u64)>,
}

impl Head {
    fn write(&self) -> Vec<u8> {
        let mut words = vec![
            VERSION,
            self.model,
            self.small,
            self.small_bytes,
            self.small_sum,
            self.marks.len() as u64,
        ];
        words.extend(self.marks.iter().flat_map(|&(at, sum)| [at as u64, sum]));
        let mut out = MAGIC.to_vec();
        out.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        out.resize(HEAD - 8, 0);
        let sum = digest(&out);
        out.extend(sum.to_le_bytes());
        out
    }

    fn read(bytes: &[u8]) -> Option<Self> {
        let (body, sum) = bytes.split_last_chunk::<8>()?;
        if bytes.len() != HEAD || digest(body) != u64::from_le_bytes(*sum) {
            return None;
        }
        let words = body.strip_prefix(MAGIC)?.as_chunks::<8>().0;
        let word = |i: usize| words.get(i).map(|w| u64::from_le_bytes(*w));
        let count = usize::try_from(word(5)?).ok()?;
        if word(0)? != VERSION || count == 0 || count > TURN_MARKS {
            return None;
        }
        let mark = |i| Some((usize::try_from(word(6 + 2 * i)?).ok()?, word(7 + 2 * i)?));
        Some(Self {
            model: word(1)?,
            small: word(2)?,
            small_bytes: word(3)?,
            small_sum: word(4)?,
            marks: (0..count).map(mark).collect::<Option<_>>()?,
        })
    }
}

struct Book {
    path: PathBuf,
    bytes: u64,
    /// Lần cuối được ghi hay mở.
    used: SystemTime,
    marks: Vec<(usize, u64)>,
}

/// Bỏ những file nào (số thứ tự) để ghi thêm `need` byte khi ổ đĩa còn trống `free`: cũ nhất trước. `None`: bỏ
/// hết cũng không đủ chỗ.
fn room(books: &[(SystemTime, u64)], need: u64, free: u64) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..books.len()).collect();
    order.sort_by_key(|&i| books[i].0);
    let mut held: u64 = books.iter().map(|book| book.1).sum();
    let mut free = free;
    let mut gone = Vec::new();
    let mut order = order.into_iter();
    while held + need > MOST || free < need + SPARE {
        let old = order.next()?;
        held -= books[old].1;
        free += books[old].1;
        gone.push(old);
    }
    Some(gone)
}

/// Các tài liệu đã lưu của một file model.
pub(crate) struct Books {
    dir: PathBuf,
    model: u64,
    found: Vec<Book>,
    writing: Option<std::thread::JoinHandle<io::Result<Book>>>,
    /// Xem `LEAST` và `GAIN`.
    limits: (usize, usize),
    /// Đã báo là ổ đĩa không đủ chỗ.
    told: bool,
}

/// File model đổi thì mọi tài liệu lưu theo nó không dùng được nữa.
fn stamp(model: &Path) -> io::Result<u64> {
    let about = std::fs::metadata(model)?;
    let time = about.modified()?.duration_since(SystemTime::UNIX_EPOCH);
    let nanos = time.map_or(0, |t| t.as_nanos() as u64);
    Ok(digest(
        &[about.len().to_le_bytes(), nanos.to_le_bytes()].concat(),
    ))
}

impl Books {
    /// Các tài liệu trong `dir`. Thư mục được tạo khi lưu lần đầu.
    pub(crate) fn open(dir: &Path, model: &Path) -> io::Result<Self> {
        let mut books = Self {
            dir: std::path::absolute(dir)?,
            model: stamp(model)?,
            found: Vec::new(),
            writing: None,
            limits: (LEAST, GAIN),
            told: false,
        };
        let Ok(list) = std::fs::read_dir(&books.dir) else {
            return Ok(books);
        };
        for path in list.filter_map(|entry| Some(entry.ok()?.path())) {
            let name = path.extension().and_then(|ext| ext.to_str());
            if name == Some("llmk-part") {
                drop_stale(&path);
            } else if name == Some("llmk-book")
                && let Some((model, book)) = glance(&path)
                && model == books.model
            {
                books.found.push(book);
            }
        }
        Ok(books)
    }

    /// Mốc xa nhất của một tài liệu mà `prompt` bắt đầu bằng nó: (tài liệu, mốc thứ mấy, số token).
    fn find(&self, prompt: &[u32]) -> Option<(usize, usize, usize)> {
        let mut at: Vec<usize> = (self.found.iter())
            .flat_map(|book| book.marks.iter().map(|mark| mark.0))
            .collect();
        at.sort_unstable();
        at.dedup();
        let ours = trails(prompt, at.into_iter());
        let mut best = None;
        for (i, book) in self.found.iter().enumerate() {
            for (m, mark) in book.marks.iter().enumerate() {
                if ours.binary_search(mark).is_ok()
                    && best.is_none_or(|(_, _, tokens)| mark.0 > tokens)
                {
                    best = Some((i, m, mark.0));
                }
            }
        }
        best
    }

    /// Nạp tài liệu giúp `prompt` đỡ phải đọc nhiều nhất, khi `kept` token đầu đã có sẵn trong RAM. File hỏng thì
    /// xoá và coi như không có.
    pub(super) fn fetch(&mut self, exp: &ExpModel, prompt: &[u32], kept: usize) -> Option<Parked> {
        self.settle();
        let (i, mark, tokens) = self.find(prompt)?;
        if tokens < kept + self.limits.1 {
            return None;
        }
        let since = Instant::now();
        let book = &mut self.found[i];
        let volume = match read(book, self.model, exp) {
            Ok(Some(volume)) => volume,
            Ok(None) => return None,
            Err(err) => {
                llmk_env::say!(
                    "llmk: bỏ {} ({err})",
                    "llmk: dropping {} ({err})",
                    book.path.display()
                );
                let gone = self.found.swap_remove(i);
                let _ = std::fs::remove_file(gone.path);
                return None;
            }
        };
        // Mã trùng chưa đủ: phải đúng từng token.
        if volume.tokens().get(..tokens) != prompt.get(..tokens) {
            return None;
        }
        book.used = SystemTime::now();
        let _ = File::options()
            .write(true)
            .open(&book.path)
            .and_then(|file| file.set_modified(book.used));
        llmk_env::say!(
            "llmk: mở lại {tokens} token đã đọc từ đĩa trong {:.1} giây",
            "llmk: reopened {tokens} already-read tokens from the drive in {:.1} seconds",
            since.elapsed().as_secs_f64()
        );
        let (seq, marks) = volume.into_sequence(exp);
        Parked::from_disk(seq, marks, mark)
    }

    /// Lưu `seq` ở nền nếu là tài liệu dài chưa có trên đĩa. `marks`: các mốc của nó.
    pub(super) fn keep(&mut self, seq: &ExpSequence, marks: &[TurnMark]) {
        self.settle();
        let (least, gain) = self.limits;
        let from = marks.partition_point(|mark| mark.tokens() < least);
        let Some(last) = marks[from..].last().map(TurnMark::tokens) else {
            return;
        };
        let have = self.find(&seq.tokens()[..last]).map_or(0, |found| found.2);
        if self.writing.is_some() || last < have + gain.min(least) {
            return;
        }
        let Some(volume) = Volume::of(seq, &marks[from..]) else {
            return;
        };
        let need = volume.pieces().iter().map(|piece| piece.len() as u64).sum();
        if let Err(err) = std::fs::create_dir_all(&self.dir) {
            self.tell(&llmk_env::text!(
                "không tạo được {} ({err})",
                "cannot create {} ({err})",
                self.dir.display()
            ));
            return;
        }
        let free = llmk_core::disk_free(&self.dir).unwrap_or(u64::MAX / 2);
        let sizes: Vec<_> = self.found.iter().map(|b| (b.used, b.bytes)).collect();
        let Some(mut gone) = room(&sizes, need, free) else {
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            self.tell(&llmk_env::text!(
                "cần {:.1} GB, ổ đĩa còn {:.1} GB và phải chừa {:.0} GB",
                "needs {:.1} GB, the drive has {:.1} GB free and {:.0} GB must be left free",
                gib(need),
                gib(free),
                gib(SPARE)
            ));
            return;
        };
        gone.sort_unstable();
        for i in gone.into_iter().rev() {
            let old = self.found.swap_remove(i);
            let _ = std::fs::remove_file(old.path);
        }
        let (dir, model) = (self.dir.clone(), self.model);
        let run = move || write(&dir, model, &volume);
        let thread = std::thread::Builder::new().name("llmk-book".into());
        self.writing = thread.spawn(run).ok();
    }

    /// Lưu cả tài liệu ngắn, để thử.
    #[cfg(test)]
    pub(crate) fn lower(&mut self, least: usize, gain: usize) {
        self.limits = (least, gain);
    }

    fn tell(&mut self, why: &str) {
        if !std::mem::replace(&mut self.told, true) {
            llmk_env::say!(
                "llmk: không lưu được tài liệu đã đọc: {why}",
                "llmk: cannot save the documents that were read: {why}"
            );
        }
    }

    /// Nhận file vừa ghi xong, và bỏ những file mà nó chứa trọn.
    fn settle(&mut self) {
        if self.writing.as_ref().is_some_and(|run| run.is_finished()) {
            self.finish();
        }
    }

    /// Đợi lượt ghi đang chạy.
    pub(crate) fn finish(&mut self) {
        let Some(run) = self.writing.take() else {
            return;
        };
        match run.join() {
            Ok(Ok(book)) => {
                self.found.retain(|old| {
                    let inside = old.marks.iter().all(|mark| book.marks.contains(mark));
                    if inside {
                        let _ = std::fs::remove_file(&old.path);
                    }
                    !inside
                });
                self.found.push(book);
            }
            Ok(Err(err)) => self.tell(&err.to_string()),
            Err(_) => self.tell(llmk_env::tr!("luồng ghi đã hỏng", "writer thread failed")),
        }
    }
}

impl Drop for Books {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Tiến trình `pid` còn chạy.
fn alive(pid: u32) -> bool {
    if cfg!(windows) {
        llmk_core::process_name(pid).is_some()
    } else {
        !Path::new("/proc").exists() || Path::new(&format!("/proc/{pid}")).exists()
    }
}

/// Xoá file ghi dở mà không còn ai ghi. Tên file mang số tiến trình; số đó có thể đã thuộc về chương trình khác,
/// nên file để yên lâu cũng là file bỏ.
fn drop_stale(path: &Path) {
    let writer = (path.file_stem().and_then(|name| name.to_str()))
        .and_then(|name| name.rsplit('-').next()?.parse().ok());
    let age = std::fs::metadata(path)
        .and_then(|about| about.modified())
        .ok()
        .and_then(|time| time.elapsed().ok());
    let old = age.is_some_and(|age| age > Duration::from_secs(STALE));
    if old || writer.is_some_and(|pid| !alive(pid)) {
        let _ = std::fs::remove_file(path);
    }
}

/// Đọc phần đầu của một file: dấu model, và những gì cần để tìm nó.
fn glance(path: &Path) -> Option<(u64, Book)> {
    let mut file = File::open(path).ok()?;
    let about = file.metadata().ok()?;
    let mut bytes = vec![0; HEAD];
    file.read_exact(&mut bytes).ok()?;
    let head = Head::read(&bytes)?;
    if head.small < HEAD as u64 || head.small.checked_add(head.small_bytes)? != about.len() {
        return None;
    }
    let book = Book {
        path: path.into(),
        bytes: about.len(),
        used: about.modified().unwrap_or(SystemTime::UNIX_EPOCH),
        marks: head.marks,
    };
    Some((head.model, book))
}

fn write(dir: &Path, model: u64, volume: &Volume) -> io::Result<Book> {
    let since = Instant::now();
    let marks = trails(volume.tokens(), volume.marks());
    let name = marks.last().map_or(0, |mark| mark.1);
    let part = dir.join(format!("{name:016x}-{}.llmk-part", std::process::id()));
    let path = dir.join(format!("{name:016x}.llmk-book"));
    let run = || -> io::Result<u64> {
        let mut file = File::create(&part)?;
        file.write_all(&[0; HEAD])?;
        let mut sums = Vec::new();
        let mut at = HEAD as u64;
        for (i, piece) in volume.pieces().into_iter().enumerate() {
            sums.extend(digest(piece).to_le_bytes());
            file.write_all(piece)?;
            at += piece.len() as u64;
            // Đẩy xuống đĩa dần, để phần chưa ghi không chiếm RAM của máy.
            if i % 128 == 127 {
                file.sync_data()?;
            }
        }
        let meta = volume.meta();
        let small = [&(sums.len() as u64).to_le_bytes(), &sums[..], &meta[..]].concat();
        file.write_all(&small)?;
        let head = Head {
            model,
            small: at,
            small_bytes: small.len() as u64,
            small_sum: digest(&small),
            marks: marks.clone(),
        };
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&head.write())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&part, &path)?;
        Ok(at + small.len() as u64)
    };
    let bytes = run().inspect_err(|_| {
        let _ = std::fs::remove_file(&part);
    })?;
    llmk_env::say!(
        "llmk: đã lưu {} token đã đọc xuống đĩa ({:.1} GB, {:.1} giây)",
        "llmk: saved {} read tokens to the drive ({:.1} GB, {:.1} seconds)",
        volume.tokens().len(),
        bytes as f64 / (1u64 << 30) as f64,
        since.elapsed().as_secs_f64()
    );
    Ok(Book {
        path,
        bytes,
        used: SystemTime::now(),
        marks,
    })
}

/// Đọc `piece` ở vị trí `at` của chính file đang mở, không đụng con trỏ chung của nó.
fn read_piece(file: &File, at: u64, piece: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(piece, at)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < piece.len() {
            let n = file.seek_read(&mut piece[done..], at + done as u64)?;
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, at, piece);
        Err(io::ErrorKind::Unsupported.into())
    }
}

/// Mở file của `book` và kiểm nó vẫn là file đã xếp vào danh mục: cùng model, cùng mốc, cùng cỡ. `None`: đường dẫn
/// giờ là file khác, chẳng hạn một tiến trình chạy model khác vừa ghi đè.
fn open_book(book: &Book, model: u64) -> Result<Option<(File, Head)>, String> {
    let io = |err: io::Error| err.to_string();
    let mut file = File::open(&book.path).map_err(io)?;
    let size = file.metadata().map_err(io)?.len();
    let mut bytes = vec![0; HEAD];
    file.read_exact(&mut bytes).map_err(io)?;
    let head =
        Head::read(&bytes).ok_or_else(|| llmk_env::tr!("file hỏng", "corrupt file").to_string())?;
    if head.model != model || head.marks != book.marks || size != book.bytes {
        return Ok(None);
    }
    Ok(Some((file, head)))
}

/// `None`: xem `open_book`. Mọi khối được đọc từ chính file vừa kiểm, và chỉ cấp bộ nhớ theo những gì file có.
fn read(book: &Book, model: u64, exp: &ExpModel) -> Result<Option<Volume>, String> {
    let broken = || llmk_env::tr!("file hỏng", "corrupt file").to_string();
    let io = |err: io::Error| err.to_string();
    let Some((mut file, head)) = open_book(book, model)? else {
        return Ok(None);
    };
    let payload = head.small.checked_sub(HEAD as u64).ok_or_else(broken)?;
    if head.small.checked_add(head.small_bytes) != Some(book.bytes) {
        return Err(broken());
    }
    let mut small = vec![0; usize::try_from(head.small_bytes).map_err(|_| broken())?];
    file.seek(SeekFrom::Start(head.small)).map_err(io)?;
    file.read_exact(&mut small).map_err(io)?;
    let (count, rest) = small.split_first_chunk::<8>().ok_or_else(broken)?;
    let count = usize::try_from(u64::from_le_bytes(*count)).map_err(|_| broken())?;
    if digest(&small) != head.small_sum || count > rest.len() {
        return Err(broken());
    }
    let (sums, meta) = rest.split_at(count);
    let mut volume = Volume::blank(exp, meta, payload).ok_or_else(broken)?;
    let mut at = HEAD as u64;
    let mut jobs = Vec::new();
    let pieces = volume.pieces_mut();
    // Mỗi khối một mã kiểm: khối thiếu mã sẽ không được đọc và giữ nguyên số 0.
    if pieces.len().checked_mul(8) != Some(count) {
        return Err(broken());
    }
    for (piece, sum) in pieces.into_iter().zip(sums.as_chunks::<8>().0) {
        let bytes = piece.len() as u64;
        jobs.push((at, piece, u64::from_le_bytes(*sum)));
        at += bytes;
    }
    if at != head.small {
        return Err(broken());
    }
    // Mỗi luồng lấy khối kế khi rảnh, đọc theo vị trí trên cùng một handle.
    let file = &file;
    let queue = std::sync::Mutex::new(jobs.into_iter());
    let work = || -> Result<(), String> {
        loop {
            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some((at, piece, sum)) = next else {
                return Ok(());
            };
            read_piece(file, at, piece).map_err(io)?;
            if digest(piece) != sum {
                return Err(broken());
            }
        }
    };
    std::thread::scope(|scope| {
        let runs: Vec<_> = (0..READERS).map(|_| scope.spawn(work)).collect();
        runs.into_iter()
            .try_for_each(|run| run.join().unwrap_or_else(|_| Err(broken())))
    })?;
    debug_assert!(volume.pieces().iter().all(|piece| piece.len() <= PIECE));
    Ok(Some(volume))
}

#[cfg(test)]
mod tests;
