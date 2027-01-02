//! Expert nguội của lô ngắn tính trên CPU, trong lúc card lo phần còn lại.
//!
//! Lô ngắn đụng tới gần hết expert, nhưng khoảng một phần tư chỉ có vài token dùng: chép cả expert qua PCIe lâu
//! hơn CPU nhân thẳng từ RAM. CPU dùng activation 16 bit: 8 bit như lúc viết thì cả lô lệch quá cổng KL. Chọn chỉ theo số token, không theo expert đang nằm ở đâu, nên kết quả không phụ
//! thuộc cache, trừ khi đang nhường RAM.

use super::*;
use llmk_consts::decoder::exp::ffn::COLD_PER_COPY;
use llmk_core::ExpertStream;
use std::thread::{Scope, ScopedJoinHandle};

pub(super) struct ColdHost {
    /// Theo chỉ số `unique`.
    pub(super) hosted: Vec<bool>,
    /// Token có ít nhất một expert nguội.
    rows: Vec<u32>,
    /// `x` của `rows`, liền nhau.
    xs: Vec<f32>,
}

type Rows = Result<Vec<f32>, SessionError>;

/// Số f32 của vùng tạm trên card cho lô `n` token: các hàng, một hàng bias 0, số hàng và hệ số.
pub(crate) fn side_len(n: usize, hidden: usize) -> usize {
    (n + 1) * hidden + 2 * n
}

/// Chia expert theo số token dùng: CPU nhận dần expert ít token nhất, tới khi số lượt nhân của nó quá
/// `COLD_PER_COPY` lần số expert còn phải chép. Expert `solo` không có trong RAM nên luôn ở lại card.
fn share(counts: &[usize], solo: &[bool], hot: &[bool]) -> Vec<bool> {
    let mut order: Vec<usize> = (0..counts.len()).filter(|&index| !solo[index]).collect();
    let all = order.len();
    order.sort_by_key(|&index| counts[index]);
    let mut hosted = vec![false; counts.len()];
    let mut work = 0;
    for (taken, index) in order.into_iter().enumerate() {
        work += counts[index];
        if work > (all - taken - 1) * COLD_PER_COPY {
            break;
        }
        hosted[index] = !hot[index];
    }
    hosted
}

impl ColdHost {
    /// `None`: lô này để card tính hết. `x` của các token phải nằm liền nhau.
    pub(super) fn plan(
        job: &MissJob<'_>,
        lists: &[(Vec<u32>, Vec<f32>)],
        hot: &[bool],
    ) -> Result<Option<Self>, SessionError> {
        if job.side == 0 {
            return Ok(None);
        }
        let counts: Vec<usize> = lists.iter().map(|(list, _)| list.len()).collect();
        let hosted = share(&counts, job.solo, hot);
        let used = |plan: &Option<MissPlan>| {
            plan.as_ref()
                .is_some_and(|(at, ..)| at.iter().any(|&index| hosted[index]))
        };
        let rows: Vec<u32> = (0..job.toks.len())
            .filter(|&t| used(&job.plans[t]))
            .map(|t| t as u32)
            .collect();
        if rows.is_empty() {
            return Ok(None);
        }
        let hidden = job.hidden;
        let mut all = vec![0f32; job.toks.len() * hidden];
        crate::gpu::dev_read(job.toks[0].xd, &mut all).map_err(layout_err)?;
        let mut xs = Vec::with_capacity(rows.len() * hidden);
        for &t in &rows {
            xs.extend_from_slice(&all[t as usize * hidden..(t as usize + 1) * hidden]);
        }
        Ok(Some(Self { hosted, rows, xs }))
    }

    /// Bắt đầu tính ở một luồng riêng, trên pool của luồng gọi.
    pub(super) fn start<'s, 'e: 's>(
        &'e self,
        scope: &'s Scope<'s, 'e>,
        job: &'e MissJob<'e>,
        stream: &'e ExpertStream<'e>,
    ) -> ScopedJoinHandle<'s, Rows> {
        let pool = llmk_cpu::WorkerPool::with_current(|pool| pool.map(std::ptr::from_ref));
        // SAFETY: pool đang cài trên luồng gọi, và luồng gọi đợi hết `scope` rồi mới gỡ nó.
        let pool = pool.map(|pool| unsafe { &*pool });
        scope.spawn(move || match pool {
            Some(pool) => pool.install(|| self.run(job, stream)),
            None => self.run(job, stream),
        })
    }

    /// Tổng expert nguội của từng token trong `rows`, cộng theo thứ tự router chọn.
    fn run(&self, job: &MissJob<'_>, stream: &ExpertStream<'_>) -> Rows {
        let mut jobs = Vec::new();
        for (row, &t) in self.rows.iter().enumerate() {
            let Some((at, _, weights)) = &job.plans[t as usize] else {
                continue;
            };
            for (&index, &scale) in at.iter().zip(weights) {
                if self.hosted[index] {
                    jobs.push(RowMiss {
                        row,
                        blob: stream.get(index)?,
                        scale,
                        bias: None,
                    });
                }
            }
        }
        let xs: Vec<&[f32]> = self.xs.chunks_exact(job.hidden).collect();
        let mut out = vec![0f32; self.xs.len()];
        let shape = (job.hidden, job.intermediate);
        routed_rows(&jobs, job.part_lens, job.types, shape, &xs, &mut out, true)
            .map_err(layout_err)?;
        Ok(out)
    }

    /// Đợi CPU rồi cộng vào hàng của từng token trong `gbuf`, sau mọi kernel expert đã xếp.
    pub(super) fn finish(
        &self,
        job: &MissJob<'_>,
        rows: ScopedJoinHandle<'_, Rows>,
    ) -> Result<(), SessionError> {
        let joined = rows.join();
        let mut out = joined.map_err(|_| {
            layout_err(llmk_env::tr!(
                "luồng tính expert nguội hỏng",
                "cold expert compute thread failed"
            ))
        })??;
        let (m, hidden) = (self.rows.len(), job.hidden);
        out.resize((m + 1) * hidden, 0.0);
        // `dev_write` chép nguyên byte, nên số hàng đi như bit của f32.
        out.extend(self.rows.iter().map(|&t| f32::from_bits(t)));
        out.resize(out.len() + m, 1.0);
        crate::gpu::dev_write(job.side, &out).map_err(layout_err)?;
        let bias = job.side + (m * hidden * 4) as u64;
        let ids = bias + (hidden * 4) as u64;
        let ones = ids + (m * 4) as u64;
        crate::gpu::rows_add((job.side, bias), (ids, ones), job.gbuf, (m, hidden))
            .map_err(layout_err)
    }
}

#[cfg(test)]
mod tests {
    use super::share;

    #[test]
    fn hot_experts_stay_on_card_without_rebudgeting() {
        assert_eq!(share(&[16; 256], &[false; 256], &[true; 256]), [false; 256]);
        let mut counts = [16; 40];
        counts[0] = 1;
        let hot = counts.map(|n| super::is_hot(n, 16));
        let hosted = share(&counts, &[false; 40], &hot);
        assert!(hosted.iter().zip(hot).all(|(&cpu, card)| cpu != card));
    }

    #[test]
    fn the_cpu_takes_the_least_used_experts_until_the_work_is_even() {
        // Hai expert một token, còn 4 expert phải chép. Thêm expert 2 token thì 4 lượt nhân so với 3 lần chép.
        let counts = [40, 1, 2, 9, 1, 5];
        let all = [false; 6];
        assert_eq!(
            share(&counts, &all, &all),
            [false, true, false, false, true, false]
        );
        // Expert 1 chỉ còn bản trên card.
        let solo = [false, true, false, false, false, false];
        assert_eq!(
            share(&counts, &solo, &all),
            [false, false, true, false, true, false]
        );
        // Mọi expert đều nhiều token dùng: card làm hết.
        assert_eq!(share(&[30, 20, 25], &all[..3], &all[..3]), [false; 3]);
        assert_eq!(share(&[], &[], &[]), [false; 0]);
    }
}
