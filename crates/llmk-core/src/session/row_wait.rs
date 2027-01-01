//! Gom hàng thành hai nửa: giao việc đọc, làm việc khác, rồi lấy byte.

use super::row_pool::Sent;
use super::*;
use crate::cache::{CacheError, LazySlots, RandomRead, RowWant};

/// Lượt gom đang đọc. Bỏ nó giữa chừng thì chỉ mất công đọc, cache hàng không đổi.
pub struct RowWait {
    want: RowWant,
    /// Hàng theo đúng thứ tự đã yêu cầu.
    dst: Vec<u8>,
    /// Hàng thiếu, theo thứ tự offset.
    buf: Vec<u8>,
    sent: Option<Sent>,
}

impl RowWait {
    /// Byte các hàng, đợi đọc xong nếu cần. Sau một lần lỗi thì không dùng lại được.
    pub fn rows(&mut self, session: &Session) -> Result<&[u8], SessionError> {
        if let Some(sent) = self.sent.take() {
            let pool = session.row_pool.as_ref();
            pool.map_or(Err(None), |pool| pool.receive(&sent, &mut self.buf))
                .map_err(|err| {
                    err.unwrap_or_else(|| {
                        CacheError::Io(
                            llmk_env::tr!("nhóm đọc hàng đã dừng", "row reader group has stopped")
                                .into(),
                        )
                    })
                })?;
            self.want.place(&self.buf, &mut self.dst);
        }
        Ok(&self.dst)
    }
}

impl GatherPlan {
    /// Tra cache và giao việc đọc hàng thiếu cho nhóm luồng đọc rồi trở về ngay. Ít hàng hoặc không
    /// có nhóm đọc thì đọc luôn tại đây.
    pub fn gather_begin(
        self,
        session: &mut Session,
        rows: &[u32],
    ) -> Result<RowWait, SessionError> {
        if rows.iter().any(|&row| u64::from(row) >= self.rows) {
            return Err(SessionError::ExpertLayout(
                llmk_env::tr!("hàng vượt kích thước bảng", "row exceeds the table size").into(),
            ));
        }
        let mut dst = vec![0u8; rows.len() * self.row_bytes];
        let size = self.row_bytes as u64;
        let want = RowWant::look(&mut session.row_cache, self.base, size, rows, &mut dst)?;
        let mut buf = vec![0u8; want.positions.len() * self.row_bytes];
        let hush = session
            .expert_cache
            .hush()
            .filter(|_| !want.positions.is_empty());
        let reader = session.expert_cache.reader_mut();
        let n = row_reads();
        let mut sent = None;
        if n >= 2 && want.positions.len() >= 2 {
            if session.row_pool.is_none() {
                session.row_pool = row_pool::RowPool::new(reader, n);
            }
            if let Some(pool) = session.row_pool.as_mut() {
                match pool.send(&want.positions, self.row_bytes, hush) {
                    Ok(turn) => sent = Some(turn),
                    Err(_) => session.row_pool = None,
                }
            }
        }
        if sent.is_none() {
            for (&pos, out) in want.positions.iter().zip(buf.chunks_mut(self.row_bytes)) {
                reader.read_at(pos, out)?;
            }
            want.place(&buf, &mut dst);
        }
        Ok(RowWait {
            want,
            dst,
            buf,
            sent,
        })
    }

    /// Đưa hàng vừa đọc vào cache hàng; trả số byte đã đọc từ file.
    pub fn gather_done(
        self,
        session: &mut Session,
        mut wait: RowWait,
    ) -> Result<u64, SessionError> {
        wait.rows(session)?;
        Ok(wait.want.commit(&wait.buf, &mut session.row_cache)?)
    }
}
