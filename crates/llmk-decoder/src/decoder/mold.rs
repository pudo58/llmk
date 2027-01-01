//! Khuôn của câu trả lời: chỉ chọn trong các token bên gọi cho phép.

use llmk_consts::decoder::gpu::sketch::TOP_MAX;

use super::sample::leaders;
use super::*;

/// Khuôn do bên gọi giữ, đi theo từng token của câu trả lời.
pub trait Mold {
    /// Token kế có bị ràng buộc không.
    fn binds(&self) -> bool;

    fn allows(&self, id: u32) -> bool;

    /// Câu trả lời vừa có thêm `id`.
    fn take(&mut self, id: u32);

    /// Các token bắt buộc kế tiếp, tối đa `most`. Chúng được viết thẳng, không hỏi model.
    fn must(&self, most: usize) -> Vec<u32>;

    /// Câu trả lời đã trọn: token kết thúc, khỏi phải hỏi model.
    fn end(&self) -> Option<u32>;
}

/// Mượn lại khuôn cho một lời gọi hàm.
pub(crate) fn again<'a>(mold: &'a mut Option<&mut dyn Mold>) -> Option<&'a mut dyn Mold> {
    match mold {
        Some(mold) => Some(&mut **mold),
        None => None,
    }
}

impl DecoderModel {
    /// Token khuôn cho phép có điểm cao nhất, hoặc bốc theo `dice` trong các token được phép. `best` là token
    /// điểm cao nhất khi đã biết.
    pub(super) fn choose_in(
        &self,
        hidden: &[f32],
        dice: Option<Dice>,
        skip: usize,
        best: Option<u32>,
        mold: &dyn Mold,
    ) -> Result<u32, DecoderError> {
        if let Some(best) = best
            && dice.is_none()
            && mold.allows(best)
        {
            return Ok(best);
        }
        let pick = |mut list: Vec<(f32, u32)>| {
            list.retain(|t| mold.allows(t.1));
            if list.is_empty() {
                return None;
            }
            Some(match dice {
                Some(dice) => dice.how.pick_from(list, &self.scripts, dice.at + skip),
                None => list.into_iter().min_by(sample::by_score)?.1,
            })
        };
        #[cfg(any(windows, target_os = "linux"))]
        if !llmk_env::LOGITS_DUMP.is_set() {
            let x = self.normalize_output(hidden)?;
            let top = mold_top(dice);
            let list =
                crate::gpu::try_leaders(&self.session, self.output, self.output_rows, &x, top)?;
            if let Some(id) = list.and_then(pick) {
                return Ok(id);
            }
        }
        let logits = self.lm_head(hidden)?;
        dump_logits(&logits)?;
        check_logits(&logits)?;
        pick(leaders(&logits, TOP_MAX))
            .or_else(|| pick(logits.iter().copied().zip(0u32..).collect()))
            .ok_or_else(|| {
                DecoderError::Layout(
                    llmk_env::tr!(
                        "khuôn không nhận token nào",
                        "the output template accepts no token"
                    )
                    .into(),
                )
            })
    }
}

/// Viết đoạn khuôn đã định sẵn.
pub(crate) trait WriteSure {
    /// Viết `must` sau `token`, và cả token kế khi còn phải hỏi model. Chuỗi giữ `token` và mọi token trả về
    /// trừ token cuối, trừ khi câu trả lời xong ở đây.
    ///
    /// Đi từng token, chỉ bỏ LM head: gộp thành lô thì mỗi token kéo theo expert trượt riêng, chậm hơn.
    fn write_sure(
        &mut self,
        token: u32,
        must: &[u32],
        dice: Option<Dice>,
        mold: &mut dyn Mold,
    ) -> Result<Vec<u32>, DecoderError>;
}

impl WriteSure for GreedyDecoder {
    fn write_sure(
        &mut self,
        token: u32,
        must: &[u32],
        dice: Option<Dice>,
        mold: &mut dyn Mold,
    ) -> Result<Vec<u32>, DecoderError> {
        let mut out = must.to_vec();
        for &id in must {
            mold.take(id);
        }
        if mold.end().is_some() {
            return Ok(out);
        }
        let mut last = token;
        for &id in must {
            self.step_token(last, false)?;
            last = id;
        }
        // Đoạn bắt buộc còn dài thì để lượt sau viết tiếp.
        if mold.must(1).is_empty() {
            let dice = dice.map(|dice| Dice {
                at: dice.at + must.len(),
                ..dice
            });
            out.push(self.draw_next(last, dice, Some(mold))?);
        }
        Ok(out)
    }
}

/// Số token đứng đầu xin card. Hầu hết lần token hợp lệ nằm ngay trong nhóm nhỏ này.
pub(super) fn mold_top(dice: Option<Dice>) -> usize {
    const FEW: usize = 32;
    dice.and_then(|dice| dice.how.card_top())
        .unwrap_or(0)
        .max(FEW)
}
