//! Lượng tử hoá activation và dot kiểu llama.cpp (`ggml-quants.c`, `quants.c`).
//!
//! Q8_0 nhân với activation Q8_0. Q4_K nhân với activation Q8_K.
//! Tích nguyên khớp scalar; phần scale f32 có thể lệch nhẹ ở đường AVX2.

use super::convert::{f16_to_f32, f32_to_f16};
use super::gemv::GemvError;
use super::pool;

pub const QK8_0: usize = 32;
pub const Q8_0_BLOCK: usize = 34;
pub const QK_K: usize = 256;
pub const Q4_K_BLOCK: usize = 144;
pub const Q8_K_BLOCK: usize = 4 + QK_K + 32;

fn nearest_int(fval: f32) -> i32 {
    let bits = (fval + 12_582_912.0).to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

pub fn quantize_row_q8_0(x: &[f32], y: &mut [u8]) -> Result<(), GemvError> {
    if !x.len().is_multiple_of(QK8_0) || y.len() != x.len() / QK8_0 * Q8_0_BLOCK {
        return Err(GemvError::Shape);
    }
    for (block, chunk) in y
        .as_chunks_mut::<Q8_0_BLOCK>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<QK8_0>().0)
    {
        let mut amax = 0f32;
        for v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        block[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for (slot, v) in block[2..].iter_mut().zip(chunk) {
            *slot = (*v * id).round() as i8 as u8;
        }
    }
    Ok(())
}

pub fn quantize_row_q8_k(x: &[f32], y: &mut [u8]) -> Result<(), GemvError> {
    if !x.len().is_multiple_of(QK_K) || y.len() != x.len() / QK_K * Q8_K_BLOCK {
        return Err(GemvError::Shape);
    }
    for (block, chunk) in y
        .as_chunks_mut::<Q8_K_BLOCK>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<QK_K>().0)
    {
        let mut max = 0f32;
        let mut amax = 0f32;
        for &v in chunk {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            block.fill(0);
            continue;
        }
        let (qs, bsums) = block[4..].split_at_mut(QK_K);
        let iscale = -127.0 / max;
        for (slot, &v) in qs.iter_mut().zip(chunk) {
            let q = nearest_int(iscale * v).min(127);
            *slot = q as i8 as u8;
        }
        for (group, sum_slot) in qs
            .as_chunks::<16>()
            .0
            .iter()
            .zip(bsums.as_chunks_mut::<2>().0.iter_mut())
        {
            let sum: i32 = group.iter().map(|b| *b as i8 as i32).sum();
            sum_slot.copy_from_slice(&(sum as i16).to_le_bytes());
        }
        block[0..4].copy_from_slice(&(1.0 / iscale).to_le_bytes());
    }
    Ok(())
}

fn f16_at(bytes: &[u8]) -> f32 {
    let mut buf = [0u8; 2];
    buf.copy_from_slice(&bytes[..2]);
    f16_to_f32(u16::from_le_bytes(buf))
}

/// Tích một hàng Q8_0 với activation Q8_0. `sumi` từng khối là i32.
pub fn dot_q8_0_q8_0(weight: &[u8], act: &[u8]) -> Result<f32, GemvError> {
    if weight.len() != act.len() || !weight.len().is_multiple_of(Q8_0_BLOCK) {
        return Err(GemvError::Shape);
    }
    let mut sumf = 0f32;
    for (wb, ab) in weight
        .as_chunks::<Q8_0_BLOCK>()
        .0
        .iter()
        .zip(act.as_chunks::<Q8_0_BLOCK>().0)
    {
        let sumi = dot_q8_0_block_i32(&wb[2..], &ab[2..]);
        sumf += (sumi as f32) * f16_at(wb) * f16_at(ab);
    }
    Ok(sumf)
}

pub fn dot_q8_0_block_i32(wq: &[u8], aq: &[u8]) -> i32 {
    let mut sumi = 0i32;
    for (&w, &a) in wq.iter().zip(aq) {
        sumi += i32::from(w as i8) * i32::from(a as i8);
    }
    sumi
}

fn le_u32(bytes: &[u8]) -> u32 {
    let mut buf = [0u8; 4];
    buf.copy_from_slice(bytes);
    u32::from_le_bytes(buf)
}

fn le_i16(bytes: &[u8]) -> i16 {
    let mut buf = [0u8; 2];
    buf.copy_from_slice(bytes);
    i16::from_le_bytes(buf)
}

/// Phần nguyên của một khối Q4_K · Q8_K: `aux32[8]` và `sum_min`.
pub fn q4k_block_ints(q4_block: &[u8], q8_block: &[u8]) -> Result<([i32; 8], i32), GemvError> {
    if q4_block.len() != Q4_K_BLOCK || q8_block.len() != Q8_K_BLOCK {
        return Err(GemvError::Shape);
    }
    let mut scales12 = [0u8; 12];
    scales12.copy_from_slice(&q4_block[4..16]);
    let q4 = &q4_block[16..144];
    let q8 = &q8_block[4..4 + QK_K];
    let bsums = &q8_block[4 + QK_K..];
    let (scales, mins) = unpack_q4k_scales(&scales12);
    let mut aux8 = [0i8; QK_K];
    let mut a_off = 0;
    let mut q_off = 0;
    for _ in 0..(QK_K / 64) {
        for l in 0..32 {
            aux8[a_off + l] = (q4[q_off + l] & 0xF) as i8;
        }
        a_off += 32;
        for l in 0..32 {
            aux8[a_off + l] = (q4[q_off + l] >> 4) as i8;
        }
        a_off += 32;
        q_off += 32;
    }
    let mut sum_min = 0i32;
    for j in 0..(QK_K / 16) {
        sum_min += i32::from(le_i16(&bsums[j * 2..j * 2 + 2])) * i32::from(mins[j / 2]);
    }
    let mut aux32 = [0i32; 8];
    let mut elem = 0;
    for (is, _) in (0..(QK_K / 32)).enumerate() {
        let scale = i32::from(scales[is]);
        for _ in 0..4 {
            for l in 0..8 {
                let prod = i32::from(q8[elem + l] as i8) * i32::from(aux8[elem + l]);
                aux32[l] += scale * prod;
            }
            elem += 8;
        }
    }
    Ok((aux32, sum_min))
}

fn unpack_q4k_scales(scales: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let mut utmp = [
        le_u32(&scales[0..4]),
        le_u32(&scales[4..8]),
        le_u32(&scales[8..12]),
        0,
    ];
    utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
    let uaux = utmp[1] & KMASK1;
    utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
    utmp[2] = uaux;
    utmp[0] &= KMASK1;
    let mut raw = [0u8; 16];
    for (slot, word) in raw.as_chunks_mut::<4>().0.iter_mut().zip(utmp) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    sc.copy_from_slice(&raw[0..8]);
    mn.copy_from_slice(&raw[8..16]);
    (sc, mn)
}

pub fn dot_q4_k_q8_k(weight_row: &[u8], act: &[u8]) -> Result<f32, GemvError> {
    if weight_row.len() != act.len() / Q8_K_BLOCK * Q4_K_BLOCK
        || !weight_row.len().is_multiple_of(Q4_K_BLOCK)
    {
        return Err(GemvError::Shape);
    }
    let mut sums = [0f32; 8];
    let mut sumf = 0f32;
    for (wb, ab) in weight_row
        .as_chunks::<Q4_K_BLOCK>()
        .0
        .iter()
        .zip(act.as_chunks::<Q8_K_BLOCK>().0)
    {
        let (aux32, sum_min) = q4k_block_ints(wb, ab)?;
        let mut d_bytes = [0u8; 4];
        d_bytes.copy_from_slice(&ab[0..4]);
        let yd = f32::from_le_bytes(d_bytes);
        let d = f16_at(wb) * yd;
        let dmin = f16_at(&wb[2..]) * yd;
        for l in 0..8 {
            sums[l] += d * (aux32[l] as f32);
        }
        sumf -= dmin * (sum_min as f32);
    }
    for lane in sums {
        sumf += lane;
    }
    Ok(sumf)
}

pub fn gemv_q8_0_llama(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if !cols.is_multiple_of(QK8_0) || x.len() != cols || y.len() != rows {
        return Err(GemvError::Shape);
    }
    let row_bytes = cols / QK8_0 * Q8_0_BLOCK;
    if weight.len() != rows * row_bytes {
        return Err(GemvError::Shape);
    }
    let mut act = vec![0u8; x.len() / QK8_0 * Q8_0_BLOCK];
    quantize_row_q8_0(x, &mut act)?;
    let y_ptr = pool::RowPtr::new(y.as_mut_ptr());
    let weight_ptr = pool::SrcPtr::new(weight.as_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            // SAFETY: `weight` sống đến khi `map_rows` trả về; mỗi luồng đọc một hàng riêng.
            let w = unsafe {
                std::slice::from_raw_parts(weight_ptr.get().add(row * row_bytes), row_bytes)
            };
            let acc = dot_q8_0_q8_0(w, &act).unwrap_or(0.0);
            // SAFETY: mỗi hàng một luồng, ghi đúng `row`, join trước khi trả `y`.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

pub fn gemv_q4_k_llama(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if !cols.is_multiple_of(QK_K) || x.len() != cols || y.len() != rows {
        return Err(GemvError::Shape);
    }
    let row_bytes = cols / QK_K * Q4_K_BLOCK;
    if weight.len() != rows * row_bytes {
        return Err(GemvError::Shape);
    }
    let mut act = vec![0u8; x.len() / QK_K * Q8_K_BLOCK];
    quantize_row_q8_k(x, &mut act)?;
    let y_ptr = pool::RowPtr::new(y.as_mut_ptr());
    let weight_ptr = pool::SrcPtr::new(weight.as_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            // SAFETY: `weight` sống đến khi `map_rows` trả về; mỗi luồng đọc một hàng riêng.
            let w = unsafe {
                std::slice::from_raw_parts(weight_ptr.get().add(row * row_bytes), row_bytes)
            };
            let acc = dot_q4_k_q8_k(w, &act).unwrap_or(0.0);
            // SAFETY: mỗi hàng một luồng, ghi đúng `row`, join trước khi trả `y`.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_integer_dot_matches_manual() {
        let x = [1.0f32, -2.0, 0.5];
        let mut padded = [0f32; 32];
        padded[..3].copy_from_slice(&x);
        let mut act = [0u8; Q8_0_BLOCK];
        quantize_row_q8_0(&padded, &mut act).unwrap();
        let mut weight = act;
        weight[2] = 3u8;
        let sumi = dot_q8_0_block_i32(&weight[2..], &act[2..]);
        let mut manual = 0i32;
        for j in 0..32 {
            manual += i32::from(weight[2 + j] as i8) * i32::from(act[2 + j] as i8);
        }
        assert_eq!(sumi, manual);
        let got = dot_q8_0_q8_0(&weight, &act).unwrap();
        let scale = f16_at(&weight) * f16_at(&act);
        assert_eq!(got, scale * (sumi as f32));
    }

    #[test]
    fn q8_k_zero_row_is_zero() {
        let x = [0f32; 256];
        let mut y = vec![1u8; Q8_K_BLOCK];
        quantize_row_q8_k(&x, &mut y).unwrap();
        assert!(y.iter().all(|b| *b == 0));
    }

    #[test]
    fn q4k_llama_dot_is_finite() {
        let mut block = vec![0u8; Q4_K_BLOCK];
        block[..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        block[2..4].copy_from_slice(&f32_to_f16(0.0).to_le_bytes());
        for i in 0..4 {
            block[4 + i] = 1;
            block[12 + i] = 1;
        }
        block[16..].fill(0x11);
        let x = vec![0.25f32; 256];
        let mut y = [0f32];
        gemv_q4_k_llama(&block, 1, 256, &x, &mut y).unwrap();
        assert!(y[0].is_finite());
        let (aux, sum_min) = {
            let mut act = vec![0u8; Q8_K_BLOCK];
            quantize_row_q8_k(&x, &mut act).unwrap();
            q4k_block_ints(&block, &act).unwrap()
        };
        assert!(aux.iter().any(|v| *v != 0) || sum_min != 0 || y[0] == 0.0);
    }
}
