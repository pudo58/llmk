//! `with_experts_stream` khi lô có expert `idle` không nằm trong cache: card đang giữ bản của chúng, nên không
//! giữ chỗ và không đọc. `f` hỏi byte của expert nào thì mới đọc expert đó, và byte không vào cache.

use super::*;

/// (vị trí trong lô, khoá, byte khi đã phải đọc).
type Late = (usize, ExpertKey, OnceLock<Vec<u8>>);

pub(super) struct LateReads {
    catalog: ExpertCatalog,
    path: std::path::PathBuf,
    /// Mở ở lần đọc đầu. Đọc có đệm, vì buffer ở đây không căn theo sector.
    reader: Mutex<Option<FileReader>>,
    items: Vec<Late>,
}

pub(super) fn mismatch() -> SessionError {
    SessionError::ExpertLayout(llmk_env::tr!("chỉ số expert lệch", "expert index mismatch").into())
}

impl LateReads {
    pub(super) fn ready(&self, i: usize) -> bool {
        self.items
            .iter()
            .any(|(at, _, cell)| *at == i && cell.get().is_some())
    }

    /// Byte của expert ở vị trí `i` của lô. Mỗi lúc một luồng đọc, expert đã đọc thì giữ tới hết lô.
    pub(super) fn get(&self, i: usize) -> Result<&[u8], SessionError> {
        let late = self.items.iter().find(|late| late.0 == i);
        let (_, key, cell) = late.ok_or_else(mismatch)?;
        if cell.get().is_none() {
            let mut reader = self.reader.lock().unwrap_or_else(|e| e.into_inner());
            if cell.get().is_none() {
                let io = |err: std::io::Error| CacheError::Io(err.to_string());
                let reader = match &mut *reader {
                    Some(reader) => reader,
                    slot => slot.insert(FileReader::open(&self.path).map_err(io)?),
                };
                let mut data = vec![0u8; self.catalog.slot_bytes()];
                self.catalog.read_expert(reader, *key, &mut data)?;
                let _ = cell.set(data);
            }
        }
        cell.get().map(Vec::as_slice).ok_or_else(mismatch)
    }
}

impl<'a> ExpertStream<'a> {
    /// Cùng lô, trải ra `n` vị trí: expert thứ `j` của `self` nằm ở `at[j]`, các vị trí còn lại là của `late`
    /// và đứng đầu thứ tự nên lấy.
    fn spread<'v>(&'v self, at: &[usize], n: usize, late: &'v LateReads) -> ExpertStream<'v>
    where
        'a: 'v,
    {
        let mut direct = vec![None; n];
        let mut miss = vec![None; n];
        for (j, &i) in at.iter().enumerate() {
            direct[i] = self.direct[j];
            miss[i] = self.miss[j];
        }
        let mut order: Vec<usize> = late.items.iter().map(|late| late.0).collect();
        order.extend(self.order.iter().map(|&j| at[j]));
        ExpertStream {
            direct,
            miss,
            cells: self.cells,
            order,
            sync: self.sync,
            pending: self.pending.clone(),
            late: Some(late),
        }
    }
}

/// Lô không đi đường đọc song song của cache: phiên đọc bằng `EarlyReads`, hoặc lô có expert `idle` ngoài cache.
pub(super) fn takes(session: &Session, keys: &[ExpertKey], idle: &[ExpertKey]) -> bool {
    let takes = (session.early.is_some() && !keys.is_empty())
        || !away(&session.expert_cache, keys, idle).is_empty();
    // Lô trùng khoá đi đường tuần tự. Không cấp thêm bảng băm cho lô đọc sớm.
    takes
        && keys
            .iter()
            .enumerate()
            .all(|(i, key)| !keys[..i].contains(key))
}

/// Vị trí trong `keys`, tăng dần, của các expert `idle` không có trong cache.
fn away(cache: &ExpertCache<FileReader>, keys: &[ExpertKey], idle: &[ExpertKey]) -> Vec<usize> {
    if idle.is_empty() {
        return Vec::new();
    }
    let idle: std::collections::HashSet<&ExpertKey> = idle.iter().collect();
    let away = |&i: &usize| idle.contains(&keys[i]) && !cache.contains(keys[i]);
    (0..keys.len()).filter(away).collect()
}

/// `with_experts_stream` cho lô mà `takes` nhận: chỉ giữ chỗ và đọc các expert ngoài `away`. Lô không có expert
/// nào như thế thì sang `early_stream`.
pub(super) fn stream<R>(
    session: &mut Session,
    keys: &[ExpertKey],
    idle: &[ExpertKey],
    f: impl FnOnce(&ExpertStream<'_>) -> Result<R, SessionError>,
) -> Result<R, SessionError> {
    let away = away(&session.expert_cache, keys, idle);
    if away.is_empty() {
        return early_stream::stream(session, keys, f);
    }
    let Some(catalog) = session.catalog.clone() else {
        return Err(mismatch());
    };
    let mut skip = away.iter().copied().peekable();
    let at: Vec<usize> = (0..keys.len())
        .filter(|i| skip.next_if_eq(i).is_none())
        .collect();
    let wanted: Vec<ExpertKey> = at.iter().map(|&i| keys[i]).collect();
    let late = LateReads {
        catalog,
        path: session.expert_cache.reader_mut().path().to_path_buf(),
        reader: Mutex::new(None),
        items: (away.iter())
            .map(|&i| (i, keys[i], OnceLock::new()))
            .collect(),
    };
    let (mut f, mut out) = (Some(f), None);
    kept(session, &wanted, &mut |inner| {
        let run = f.take().ok_or_else(mismatch)?;
        out = Some(run(&inner.spread(&at, keys.len(), &late))?);
        Ok(())
    })?;
    out.ok_or_else(mismatch)
}

/// `with_experts_stream` cho `stream`, gọi qua `dyn`: hai hàm gọi lẫn nhau, không có `dyn` thì kiểu closure lồng
/// nhau vô hạn.
fn kept(
    session: &mut Session,
    keys: &[ExpertKey],
    f: &mut dyn FnMut(&ExpertStream<'_>) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    session.with_experts_stream(keys, &[], |inner| f(inner))
}
