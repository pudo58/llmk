//! Giải lượng tử một ma trận thành f16, một lần, trước khi copy lên GPU.

use llmk_core::GgmlType;

use crate::embedding::dequant_row;

pub(crate) fn pack_f16(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>, String> {
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| llmk_env::tr!("tràn kích thước f16", "f16 size overflow").to_string())?;
    if rows == 0 || cols == 0 {
        return Err(llmk_env::tr!("ma trận rỗng", "empty matrix").into());
    }
    if !raw.len().is_multiple_of(rows) {
        return Err(llmk_env::tr!(
            "byte không chia hết cho số hàng",
            "byte count is not divisible by the number of rows"
        )
        .into());
    }
    let row_bytes = raw.len() / rows;
    let mut out = vec![0u16; n];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows)
        .max(1);
    if threads == 1 || n < 256 * 1024 {
        pack_rows(ty, raw, &mut out, cols, row_bytes)?;
        return Ok(out);
    }
    let chunk = rows.div_ceil(threads);
    let raw_ptr = SendConst(raw.as_ptr());
    let out_ptr = SendMut(out.as_mut_ptr());
    let mut failed: Option<String> = None;
    std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for t in 0..threads {
            let start = t * chunk;
            if start >= rows {
                break;
            }
            let end = (start + chunk).min(rows);
            joins.push(scope.spawn(move || {
                let raw_n = (end - start) * row_bytes;
                let out_n = (end - start) * cols;
                // SAFETY: mỗi luồng một dải hàng rời; `raw`/`out` sống đến khi scope join.
                let raw_rows = unsafe {
                    std::slice::from_raw_parts(raw_ptr.get().add(start * row_bytes), raw_n)
                };
                let out_rows = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.get().add(start * cols), out_n)
                };
                pack_rows(ty, raw_rows, out_rows, cols, row_bytes)
            }));
        }
        for join in joins {
            if let Err(err) = join.join().expect("luồng pack") {
                failed = Some(err);
            }
        }
    });
    match failed {
        Some(err) => Err(err),
        None => Ok(out),
    }
}

#[derive(Clone, Copy)]
struct SendConst(*const u8);
// SAFETY: mỗi luồng chỉ đọc một dải byte rời của buffer còn sống trong `thread::scope`.
unsafe impl Send for SendConst {}

impl SendConst {
    fn get(self) -> *const u8 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendMut(*mut u16);
// SAFETY: mỗi luồng chỉ ghi một dải hàng rời của buffer còn sống trong `thread::scope`.
unsafe impl Send for SendMut {}

impl SendMut {
    fn get(self) -> *mut u16 {
        self.0
    }
}

fn pack_rows(
    ty: GgmlType,
    raw: &[u8],
    out: &mut [u16],
    cols: usize,
    row_bytes: usize,
) -> Result<(), String> {
    let mut tmp = vec![0f32; cols];
    for (raw_row, out_row) in raw.chunks(row_bytes).zip(out.chunks_mut(cols)) {
        dequant_row(ty, raw_row, &mut tmp).map_err(|_| {
            llmk_env::text!("không giải lượng tử {ty:?}", "cannot dequantize {ty:?}")
        })?;
        for (dst, src) in out_row.iter_mut().zip(tmp.iter()) {
            *dst = llmk_cpu::f32_to_f16(*src);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_matrix_packs_to_the_same_f16_bits() {
        let raw = [1.0f32, -2.0, 0.5, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let packed = pack_f16(GgmlType::F32, &raw, 2, 2).unwrap();
        let expect = [1.0f32, -2.0, 0.5, 0.0].map(llmk_cpu::f32_to_f16);
        assert_eq!(packed, expect);
    }
}
