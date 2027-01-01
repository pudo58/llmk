//! Hàng PLE của một token decode: giao việc đọc từ đầu token, lấy khi tới lớp cần.

use super::*;
use std::cell::{OnceCell, RefCell};

/// Vector PLE của một token. Lớp trước lớp PLE đầu tiên chạy được trong lúc hàng còn đang đọc.
pub(crate) struct PleToken {
    table: llmk_core::GatherPlan,
    wait: RefCell<llmk_core::RowWait>,
    vec: OnceCell<Vec<f32>>,
}

impl PleToken {
    /// Bắt đầu đọc hàng của `token` (sau `before`).
    pub(crate) fn begin(
        session: &mut Session,
        table: llmk_core::GatherPlan,
        cfg: &ExpConfig,
        before: &[u32],
        token: u32,
    ) -> Result<Self, ExpError> {
        let rows = batch_rows(&cfg.ple, before, &[token])?;
        Ok(Self {
            table,
            wait: RefCell::new(table.gather_begin(session, &rows)?),
            vec: OnceCell::new(),
        })
    }

    /// Vector PLE, cùng byte với `gather_many`. Lần đầu đợi đọc xong rồi giải nén.
    pub(crate) fn get(&self, session: &Session, cfg: &ExpConfig) -> Result<&[f32], ExpError> {
        if let Some(vec) = self.vec.get() {
            return Ok(vec);
        }
        let started = std::time::Instant::now();
        let mut wait = self.wait.borrow_mut();
        let raw = wait.rows(session)?;
        let head = cfg.ple.head_dim;
        let mut vec = vec![0f32; cfg.ple.heads * head];
        for (row, out) in raw
            .chunks(self.table.row_bytes().max(1))
            .zip(vec.chunks_mut(head.max(1)))
        {
            dequant_row(self.table.ty(), row, out).map_err(|_| {
                ExpError::Layout(llmk_env::tr!("giải nén hàng PLE", "PLE row decompression").into())
            })?;
        }
        GATHER_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        Ok(self.vec.get_or_init(|| vec))
    }

    /// Đưa hàng vừa đọc vào cache hàng.
    pub(crate) fn finish(self, session: &mut Session) -> Result<(), ExpError> {
        let bytes = self.table.gather_done(session, self.wait.into_inner())?;
        GATHER_ROWS.fetch_add(bytes / self.table.row_bytes().max(1) as u64, Relaxed);
        Ok(())
    }
}
