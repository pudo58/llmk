//! Expert routed của một token: chia phần card và phần CPU, tính, và nhận expert trượt lên card.

use super::*;
use crate::gpu::{ExpertHold, SharedMats};

/// Kiểu và kích thước expert routed của một lớp.
#[derive(Clone, Copy)]
pub(super) struct Shape<'a> {
    pub(super) layer: usize,
    pub(super) part_lens: &'a [usize],
    pub(super) types: [GemvDType; 3],
    pub(super) hidden: usize,
    pub(super) intermediate: usize,
    pub(super) oss: Option<&'a FfnOss>,
    /// Số expert routed của cả model.
    pub(super) total: usize,
}

impl<'a> Shape<'a> {
    pub(super) fn new(cfg: &ExpConfig, layer: usize, w: &'a FfnWeights) -> Self {
        Self {
            layer,
            part_lens: w.part_lens.as_slice(),
            types: w.types,
            hidden: cfg.hidden,
            intermediate: cfg.ffn,
            oss: w.oss.as_ref(),
            total: cfg.n_layers * cfg.experts,
        }
    }

    pub(super) fn key(&self, expert: u32) -> ExpertKey {
        ExpertKey {
            layer: self.layer as u32,
            expert,
        }
    }

    /// Đưa expert lên card nếu chưa có, và giữ ô của nó tới khi bỏ `ExpertHold`. `blob` rỗng: card đang giữ bản
    /// duy nhất.
    pub(super) fn hold(
        &self,
        key: ExpertKey,
        blob: &[u8],
    ) -> Result<Option<ExpertHold>, GemvError> {
        if blob.is_empty() {
            return Ok(crate::gpu::hold_cached(key));
        }
        crate::gpu::hold_expert(crate::gpu::ExpertJob {
            key,
            blob,
            part_lens: self.part_lens,
            types: self.types,
            hidden: self.hidden,
            intermediate: self.intermediate,
        })
    }

    /// Tính một expert trên CPU, đồng thời chép nó lên card cho token sau.
    fn one(&self, id: u32, blob: &[u8], x: &[f32], out: &mut [f32]) -> Result<(), GemvError> {
        let (hidden, inter) = (self.hidden, self.intermediate);
        let ew = expert_weights_from_packed(blob, self.part_lens, hidden, inter)
            .map_err(|_| GemvError::Shape)?;
        let _hold = self.hold(self.key(id), blob)?;
        let [gate, up, down] = self.types;
        swiglu_parts(
            gate, up, down, ew.gate, ew.up, ew.down, hidden, inter, x, out,
        )
    }
}

/// Router đã chọn xong cho một token. `logits` là trọng số theo ID expert.
#[derive(Clone, Copy)]
pub(super) struct Picked<'a> {
    pub(super) shape: Shape<'a>,
    pub(super) ids: &'a [u32],
    pub(super) logits: &'a [f32],
    pub(super) x: &'a [f32],
}

/// Phần của một token tính trên card: expert đã có sẵn ở đó, đang được giữ ô.
struct OnCard {
    holds: Vec<ExpertHold>,
    keys: Vec<ExpertKey>,
    scales: Vec<f32>,
    /// Vị trí trong `ids` của các expert còn lại.
    missed: Vec<usize>,
}

/// Con trỏ đầu ra trên card (shared và expert có sẵn; 0 khi không có gì chạy trên card) và phần trượt
/// tính trên CPU.
pub(super) type Queued = (u64, Option<Vec<f32>>);

impl Picked<'_> {
    pub(super) fn keys(&self) -> Vec<ExpertKey> {
        self.ids.iter().map(|&id| self.shape.key(id)).collect()
    }

    /// Chạy `f` với byte các expert của token, theo thứ tự `ids`. Expert mà RAM không có, card còn giữ thì byte
    /// rỗng, để không phải đọc đĩa (`card_first`); nó được giữ trên card tới khi `f` xong, nên không bị đẩy ra
    /// giữa chừng.
    pub(super) fn with_blobs<R>(
        &self,
        session: &mut Session,
        f: impl FnOnce(&[&[u8]]) -> Result<R, SessionError>,
    ) -> Result<R, SessionError> {
        let keys = self.keys();
        if !card_first(session, self.shape.total) {
            return session.with_experts(&keys, f);
        }
        let hold = |key: &ExpertKey| {
            let gone = !session.in_ram(*key);
            gone.then(|| crate::gpu::hold_cached(*key)).flatten()
        };
        let solo: Vec<Option<crate::gpu::ExpertHold>> = keys.iter().map(hold).collect();
        let need: Vec<ExpertKey> = (keys.iter().zip(&solo))
            .filter(|(_, solo)| solo.is_none())
            .map(|(key, _)| *key)
            .collect();
        session.with_experts(&need, |got| {
            let mut got = got.iter();
            let one = |solo: &Option<_>| match solo {
                Some(_) => None,
                None => got.next().copied(),
            };
            let blobs: Vec<&[u8]> = solo
                .iter()
                .map(one)
                .map(Option::unwrap_or_default)
                .collect();
            f(&blobs)
        })
    }

    fn split(&self, blobs: &[&[u8]]) -> Result<OnCard, SessionError> {
        let mut card = OnCard {
            holds: Vec::with_capacity(self.ids.len()),
            keys: Vec::with_capacity(self.ids.len()),
            scales: Vec::with_capacity(self.ids.len()),
            missed: Vec::new(),
        };
        for (index, &id) in self.ids.iter().enumerate() {
            let key = self.shape.key(id);
            let hold = if crate::gpu::expert_cached(key) {
                self.shape.hold(key, blobs[index]).map_err(layout_err)?
            } else {
                None
            };
            match hold {
                Some(hold) => {
                    card.holds.push(hold);
                    card.keys.push(key);
                    card.scales.push(self.logits[id as usize]);
                }
                None => card.missed.push(index),
            }
        }
        Ok(card)
    }

    /// Xếp shared và phần `card` của token lên card. Trả con trỏ đầu ra, 0 khi không có gì để xếp,
    /// `None` khi card không nhận.
    fn begin(
        &self,
        card: &OnCard,
        x_dev: u64,
        shared: Option<(SharedMats, f32)>,
    ) -> Result<Option<u64>, SessionError> {
        if card.keys.is_empty() && shared.is_none() {
            return Ok(Some(0));
        }
        crate::gpu::moe_routed_begin(
            &card.keys,
            &card.scales,
            self.x,
            x_dev,
            self.shape.hidden,
            self.shape.intermediate,
            shared,
        )
        .map_err(layout_err)
    }

    /// Cộng các expert ở vị trí `at` của `ids` vào `out`, tính theo lô trên CPU.
    fn on_cpu(&self, blobs: &[&[u8]], at: &[usize], out: &mut [f32]) -> Result<(), SessionError> {
        let blobs: Vec<&[u8]> = at.iter().map(|&i| blobs[i]).collect();
        let ids: Vec<u32> = at.iter().map(|&i| self.ids[i]).collect();
        let s = &self.shape;
        let (hidden, inter) = (s.hidden, s.intermediate);
        routed_batched(
            &blobs,
            &ids,
            self.logits,
            s.part_lens,
            s.types,
            hidden,
            inter,
            self.x,
            s.oss,
            out,
        )
        .map_err(layout_err)
    }

    /// Đường decode: shared và expert đã có trên card được xếp mà không đợi, phần trượt tính trên CPU, rồi vài
    /// expert trượt được chép lên card cho token sau.
    pub(super) fn queue(
        &self,
        blobs: &[&[u8]],
        x_dev: u64,
        shared: Option<(SharedMats, f32)>,
        admission: &mut Admission,
        since: &mut std::time::Instant,
    ) -> Result<Option<Queued>, SessionError> {
        let card = self.split(blobs)?;
        moe_tick(1, since);
        let Some(y) = self.begin(&card, x_dev, shared)? else {
            return Ok(None);
        };
        moe_tick(2, since);
        let OnCard { holds, missed, .. } = card;
        let cpu = if missed.is_empty() {
            None
        } else {
            let mut out = vec![0f32; self.shape.hidden];
            self.on_cpu(blobs, &missed, &mut out)?;
            Some(out)
        };
        moe_tick(3, since);
        // Kernel MoE còn xếp trên stream khi bỏ hold: copy expert mới vào slot cũ chỉ chạy
        // sau mọi kernel đã xếp (`Device::upload_queued` ghi `compute_done` trước copy).
        drop(holds);
        MOE_N[0].fetch_add(missed.len() as u64, Ordering::Relaxed);
        let (window, budget) = (admit_window(), insert_budget());
        let mut inserted = 0usize;
        for &index in &missed {
            let key = self.shape.key(self.ids[index]);
            match admit(admission, key, window, inserted, budget) {
                Decision::Take => {}
                Decision::Skip => continue,
                Decision::Stop => break,
            }
            inserted += 1;
            drop(self.shape.hold(key, blobs[index]).map_err(layout_err)?);
        }
        MOE_N[1].fetch_add(inserted as u64, Ordering::Relaxed);
        moe_tick(4, since);
        Ok(Some((y, cpu)))
    }

    /// Đường mà `x` ở host: phần trên card và phần CPU chạy cùng lúc, đợi cả hai rồi cộng vào
    /// `out`. `false`: card không nhận, `out` chưa đổi.
    pub(super) fn run(
        &self,
        blobs: &[&[u8]],
        shared: Option<(SharedMats, f32)>,
        out: &mut [f32],
    ) -> Result<bool, SessionError> {
        // Expert đã trên card tính trên card; expert miss tính trên CPU cùng lúc, đọc thẳng RAM,
        // không chép 2 MB qua PCIe trên đường găng.
        let card = self.split(blobs)?;
        let Some(y) = self.begin(&card, 0, shared)? else {
            return Ok(false);
        };
        let mut cpu = vec![0f32; self.shape.hidden];
        if !card.missed.is_empty()
            && let Err(err) = self.on_cpu(blobs, &card.missed, &mut cpu)
        {
            // Card vẫn đang chạy trên scratch; đợi xong trước khi trả lỗi.
            let mut sink = vec![0f32; self.shape.hidden];
            if y != 0 {
                let _ = crate::gpu::moe_routed_finish(y, &mut sink);
            }
            return Err(err);
        }
        if y != 0 {
            crate::gpu::moe_routed_finish(y, out).map_err(layout_err)?;
        }
        drop(card.holds);
        for (slot, value) in out.iter_mut().zip(&cpu) {
            *slot += value;
        }
        // Đưa vài expert miss lên card cho token sau. Copy chạy trên stream riêng, không đợi.
        for &index in card.missed.iter().take(insert_budget()) {
            let key = self.shape.key(self.ids[index]);
            drop(self.shape.hold(key, blobs[index]).map_err(layout_err)?);
        }
        Ok(true)
    }

    /// Mọi expert trên CPU, cộng vào `out`. Đi từng expert khi cache RAM không giữ đủ cùng lúc hoặc chỉ có
    /// một luồng.
    pub(super) fn host(&self, session: &mut Session, out: &mut [f32]) -> Result<(), ExpError> {
        let hidden = self.shape.hidden;
        let mut scratch = vec![0f32; hidden];
        let parallel = self.ids.len() > 1
            && session.expert_cache().capacity() >= self.ids.len()
            && WorkerPool::with_current(|pool| pool.is_some_and(|pool| pool.workers() > 1));
        if self.shape.oss.is_some() && parallel {
            return self.host_stream(session, out, |_, _| Ok(()));
        }
        if self.shape.oss.is_some() {
            for at in 0..self.ids.len() {
                session.with_expert(self.shape.key(self.ids[at]), |blob| {
                    let mut blobs = [&[][..]; ROUTE_SLOTS];
                    blobs[at] = blob;
                    self.on_cpu(&blobs[..self.ids.len()], &[at], out)
                })?;
            }
            return Ok(());
        }
        if !parallel {
            for &id in self.ids {
                scratch.fill(0.0);
                session.with_expert(self.shape.key(id), |blob| {
                    self.shape
                        .one(id, blob, self.x, &mut scratch)
                        .map_err(layout_err)
                })?;
                let scale = self.logits[id as usize];
                for (slot, value) in out.iter_mut().zip(&scratch) {
                    *slot += scale * value;
                }
            }
            return Ok(());
        }
        session.with_experts(&self.keys(), |blobs| {
            if !crate::gpu::gpu_on() {
                let all: Vec<usize> = (0..self.ids.len()).collect();
                return self.on_cpu(blobs, &all, out);
            }
            add_routed(
                self.ids,
                self.logits,
                hidden,
                out,
                &mut scratch,
                &|i, id, dst| self.shape.one(id, blobs[i], self.x, dst),
            )
            .map_err(layout_err)
        })?;
        Ok(())
    }
}

impl Picked<'_> {
    /// Như `host`, tính các expert đang có trong RAM trong lúc các expert còn lại đọc từ SSD. Tính xong hết,
    /// `after` nhận vị trí trong `ids` và byte của từng expert. Phần của mỗi expert để riêng rồi cộng, và `after`
    /// được gọi, theo thứ tự `ids`: kết quả không phụ thuộc expert nào đọc xong trước.
    pub(super) fn host_stream(
        &self,
        session: &mut Session,
        out: &mut [f32],
        mut after: impl FnMut(usize, &[u8]) -> Result<(), SessionError>,
    ) -> Result<(), ExpError> {
        let hidden = self.shape.hidden;
        let mut each = vec![0f32; self.ids.len() * hidden];
        session.with_experts_stream(&self.keys(), &[], |stream| {
            let mut left = stream.order().to_vec();
            while !left.is_empty() {
                let (mut now, rest): (Vec<usize>, Vec<usize>) =
                    left.iter().partition(|&&i| stream.ready_now(i));
                left = rest;
                if now.is_empty() {
                    now.push(left.remove(0));
                }
                let got = now.iter().map(|&i| Ok((i, stream.get(i)?)));
                let got = got.collect::<Result<Vec<_>, SessionError>>()?;
                self.apart(&got, &mut each)?;
            }
            (0..self.ids.len()).try_for_each(|i| after(i, stream.get(i)?))
        })?;
        for row in each.chunks_exact(hidden) {
            out.iter_mut().zip(row).for_each(|(sum, x)| *sum += x);
        }
        Ok(())
    }

    /// Expert thứ `i` (byte `blob`) ghi vào hàng `i` của `each`.
    fn apart(&self, got: &[(usize, &[u8])], each: &mut [f32]) -> Result<(), SessionError> {
        let s = &self.shape;
        let jobs = got.iter().map(|&(i, blob)| RowMiss {
            row: i,
            blob,
            scale: self.logits[self.ids[i] as usize],
            bias: s.oss.map(|oss| oss.expert(self.ids[i] as usize)),
        });
        let jobs: Vec<_> = jobs.collect();
        let xs = vec![self.x; self.ids.len()];
        routed_rows(
            &jobs,
            s.part_lens,
            s.types,
            (s.hidden, s.intermediate),
            &xs,
            each,
            false,
        )
        .map_err(layout_err)
    }
}

/// Ba ma trận shared của lớp trên card. `None` khi chưa ghim ở đó hoặc model không có shared.
pub(super) fn shared_mats(
    session: &Session,
    cfg: &ExpConfig,
    w: &FfnWeights,
) -> Option<SharedMats> {
    let [gate, up, down] = w.shared.as_ref()?.mats.map(|m| m.bytes(session));
    crate::gpu::lookup_shared(gate, up, down, cfg.ffn, cfg.hidden)
}

/// Shared của một token cho `Picked`: `Some(None)` khi model không có shared, `Some(Some(..))` là ma
/// trận trên card và cổng tại `x`. `None`: model có shared nhưng nó không ở card.
pub(super) fn shared_job(
    session: &Session,
    cfg: &ExpConfig,
    w: &FfnWeights,
    x: &[f32],
) -> Option<Option<(SharedMats, f32)>> {
    let Some(shared) = &w.shared else {
        return Some(None);
    };
    shared_mats(session, cfg, w).map(|mats| Some((mats, gate_dot(&shared.gate, x))))
}

/// Như `shared_mats` kèm cổng, cho đường đã chọn chạy trên card: thiếu là lỗi.
pub(super) fn shared_on_card<'a>(
    session: &Session,
    cfg: &ExpConfig,
    w: &'a FfnWeights,
    layer: usize,
) -> Result<(SharedMats, &'a [f32]), ExpError> {
    shared_mats(session, cfg, w)
        .zip(w.shared.as_ref().map(|shared| shared.gate.as_slice()))
        .ok_or_else(|| {
            ExpError::Layout(llmk_env::text!(
                "shared expert lớp {layer} không ở card",
                "shared expert of layer {layer} is not on the card"
            ))
        })
}

/// Cổng sigmoid tại `x`; 1 khi không có cổng (FFN thường).
pub(super) fn gate_dot(gate_vec: &[f32], x: &[f32]) -> f32 {
    if gate_vec.is_empty() {
        return 1.0;
    }
    let mut dot = 0.0f32;
    for (w, v) in gate_vec.iter().zip(x) {
        dot += w * v;
    }
    sigmoid(dot)
}
