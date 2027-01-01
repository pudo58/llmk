//! Kế hoạch trọng số dense trên card: tensor resident nào ghim, nối với tensor nào, dạng và số
//! byte trên card. Dự toán VRAM (`vram_layout`) và lúc ghim (`ExpertCache::pin`) dùng chung
//! kế hoạch này, nên hai bên không thể lệch nhau.

use super::*;

/// Dạng ma trận dense trên card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DevForm {
    /// Chép nguyên f32.
    F32,
    /// Giữ byte lượng tử Q4_K.
    Q4,
    /// Giữ byte lượng tử Q6_K.
    Q6,
    /// Giữ byte Q8_0 nguyên khối; kernel đổi sang f16 như dạng `F16`, trùng bit.
    Q8,
    /// Giải sang f16 khi ghim (BF16, Q5_0).
    F16,
}

#[derive(Clone)]
pub(crate) struct MatSpec {
    pub name: String,
    /// Tensor cùng kiểu và số cột có hàng nối sau `name` trên card (`attn_qkv` + `attn_gate`,
    /// `ssm_beta` + `ssm_alpha` của `qwen35moe`): đường card đọc một ma trận như bản gộp sẵn.
    pub then: Option<String>,
    pub ty: GgmlType,
    /// Hàng trên card, gồm cả hàng của `then`.
    pub rows: usize,
    pub cols: usize,
    /// Byte nguồn: tensor đầu rồi `then`, đúng thứ tự hàng.
    pub src_bytes: u64,
    pub form: DevForm,
    /// Byte trên card theo `form`.
    pub bytes: u64,
}

/// Mọi ma trận resident 2 chiều kiểu GEMV được, theo thứ tự tensor trong file. Tensor nối
/// sau tensor khác (`JOIN_SUFFIXES`) không có mục riêng. Chỉ nối khi cùng kiểu, cùng số cột
/// và tensor đầu hết đúng biên khối lượng tử, để byte nối liền là một ma trận hợp lệ.
pub(crate) fn resident_mats(index: &GgufIndex) -> Result<Vec<MatSpec>, String> {
    let mut out = Vec::new();
    let shape = |tensor: &TensorInfo| -> Result<Option<(usize, usize)>, String> {
        if tensor.class != TensorClass::Resident || tensor.dims.len() != 2 || !gemv_ty(tensor.ty) {
            return Ok(None);
        }
        let cols = usize::try_from(tensor.dims[0])
            .map_err(|_| llmk_env::text!("{} cột", "{} columns", tensor.name))?;
        let rows = usize::try_from(tensor.dims[1])
            .map_err(|_| llmk_env::text!("{} hàng", "{} rows", tensor.name))?;
        Ok((rows > 0 && cols > 0).then_some((rows, cols)))
    };
    let find = |name: &str| index.tensors.iter().find(|t| t.name == name);
    let mut joined = std::collections::HashSet::new();
    for tensor in &index.tensors {
        let Some((rows, cols)) = shape(tensor)? else {
            continue;
        };
        let next = JOIN_SUFFIXES.iter().find_map(|(head, tail)| {
            let stem = tensor.name.strip_suffix(head)?;
            let next = find(&format!("{stem}{tail}"))?;
            let same = shape(next).ok().flatten().is_some_and(|(_, c)| c == cols);
            (same && next.ty == tensor.ty && whole_blocks(tensor.ty, rows, cols)).then_some(next)
        });
        let (then, rows, src_bytes) = match next {
            Some(next) => {
                joined.insert(next.name.clone());
                let extra = shape(next)?.map_or(0, |(r, _)| r);
                let src = tensor.nbytes.checked_add(next.nbytes).ok_or_else(|| {
                    llmk_env::text!(
                        "{} tràn byte nguồn",
                        "{} source byte count overflow",
                        tensor.name
                    )
                })?;
                (Some(next.name.clone()), rows + extra, src)
            }
            None => (None, rows, tensor.nbytes),
        };
        let (form, bytes) = form_of(tensor.ty, rows, cols, src_bytes)?;
        out.push(MatSpec {
            name: tensor.name.clone(),
            then,
            ty: tensor.ty,
            rows,
            cols,
            src_bytes,
            form,
            bytes,
        });
    }
    out.retain(|mat| !joined.contains(&mat.name));
    Ok(out)
}

/// `rows` × `cols` phần tử chia hết cho khối của `ty`: hàng tiếp theo bắt đầu ở khối mới.
fn whole_blocks(ty: GgmlType, rows: usize, cols: usize) -> bool {
    let (elems, _) = ty.block();
    (rows as u64)
        .checked_mul(cols as u64)
        .is_some_and(|n| elems != 0 && n.is_multiple_of(elems))
}

/// Dạng trên card và số byte. F32 chép nguyên; Q4_K/Q6_K giữ byte lượng tử và phải đủ khối
/// 256 phần tử khớp byte nguồn, nếu không thì báo lỗi ngay lúc lập kế hoạch (lúc ghim cũng
/// không giải được); Q8_0 giữ nguyên khối 34 byte; kiểu khác giải sang f16.
fn form_of(ty: GgmlType, rows: usize, cols: usize, src: u64) -> Result<(DevForm, u64), String> {
    let elems = u64::try_from(rows)
        .ok()
        .and_then(|rows| {
            u64::try_from(cols)
                .ok()
                .and_then(|cols| rows.checked_mul(cols))
        })
        .ok_or_else(|| llmk_env::tr!("tràn số phần tử", "element count overflow").to_string())?;
    let times = |width: u64| {
        elems
            .checked_mul(width)
            .ok_or_else(|| llmk_env::tr!("tràn byte GPU", "GPU byte count overflow").to_string())
    };
    if ty == GgmlType::F32 {
        return Ok((DevForm::F32, times(4)?));
    }
    if ty == GgmlType::Q8_0 {
        let bytes = (elems.is_multiple_of(32) && cols.is_multiple_of(32))
            .then(|| (elems / 32).checked_mul(34))
            .flatten();
        return match bytes {
            Some(bytes) if bytes == src => Ok((DevForm::Q8, bytes)),
            _ => Err(llmk_env::text!(
                "q8_0 lệch khối lượng tử: {src} byte nguồn",
                "q8_0 does not match its quantized blocks: {src} source bytes"
            )),
        };
    }
    let quant = match ty {
        GgmlType::Q4K => Some(DevForm::Q4),
        GgmlType::Q6K => Some(DevForm::Q6),
        _ => None,
    };
    if let Some(form) = quant {
        let (_, block) = ty.block();
        let bytes = (elems.is_multiple_of(256))
            .then(|| (elems / 256).checked_mul(block))
            .flatten();
        return match bytes {
            Some(bytes) if bytes == src => Ok((form, bytes)),
            _ => Err(llmk_env::text!(
                "{} lệch khối lượng tử: {src} byte nguồn",
                "{} does not match its quantized blocks: {src} source bytes",
                ty.name()
            )),
        };
    }
    Ok((DevForm::F16, times(2)?))
}

/// Chỗ của một ma trận trong khối chung: (ma trận đầu khối, byte từ đầu khối, byte cả khối).
pub(crate) type Place = (usize, u64, u64);

pub(crate) fn places(mats: &[MatSpec]) -> Vec<Option<Place>> {
    let mut out = vec![None; mats.len()];
    let names: std::collections::HashMap<&str, usize> = mats
        .iter()
        .enumerate()
        .map(|(i, mat)| (mat.name.as_str(), i))
        .collect();
    let joins = |a: &MatSpec, b: &MatSpec| {
        matches!(a.form, DevForm::Q4 | DevForm::Q6) && (a.form, a.cols) == (b.form, b.cols)
    };
    for group in llmk_consts::decoder::gpu::TOGETHER {
        for stem in mats.iter().filter_map(|m| m.name.strip_suffix(group[0])) {
            let found = group
                .iter()
                .map(|tail| names.get(&*format!("{stem}{tail}")));
            let found: Vec<usize> = found.flatten().copied().collect();
            for run in found.chunk_by(|&a, &b| joins(&mats[a], &mats[b])) {
                let all = run.iter().map(|&i| mats[i].bytes).sum();
                let mut at = 0;
                for &i in run.iter().filter(|_| run.len() > 1) {
                    out[i] = Some((run[0], at, all));
                    at += mats[i].bytes;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
