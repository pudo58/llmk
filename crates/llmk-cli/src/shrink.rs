//! `llmk shrink`: nén expert Q6_K của file Qwen4 xuống Q4_K rồi ghi ra file mới nhỏ hơn.
//!
//! Đầu file giữ nguyên độ dài, chỉ sửa kiểu và vị trí của tensor; phần dữ liệu được xếp lại sát
//! nhau. Tensor không đổi được chép từng byte. File cũ chỉ được đọc.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use llmk_consts::cli::print::GIB;
use llmk_consts::cli::shrink::CHUNK_BLOCKS;
use llmk_consts::cpu::q4k::{BLOCK_BYTES, QK_K};
use llmk_consts::cpu::q6k::Q6_K_BLOCK;
use llmk_core::{Arch, GgmlType, GgufIndex, TensorClass, TensorInfo, open};
use llmk_cpu::{dequant_block_q4_k, dequant_block_q6_k, pack_block_q4_k};

use crate::error::Stop;

/// Một tensor của file mới. `offset` tính từ đầu phần dữ liệu.
struct Move<'a> {
    old: &'a TensorInfo,
    pack: bool,
    offset: u64,
}

impl Move<'_> {
    fn ty(&self) -> GgmlType {
        match self.pack {
            true => GgmlType::Q4K,
            false => self.old.ty,
        }
    }

    fn bytes(&self) -> u64 {
        match self.pack {
            true => self.old.nbytes / Q6_K_BLOCK as u64 * BLOCK_BYTES as u64,
            false => self.old.nbytes,
        }
    }
}

pub(crate) fn convert(model: &Path, out: &Path) -> Result<(), Stop> {
    run(model, out).map_err(Stop::Data)
}

fn run(model: &Path, out: &Path) -> Result<(), String> {
    let mut part = out.as_os_str().to_os_string();
    part.push(".part");
    let part = PathBuf::from(part);
    for path in [out, &part] {
        if path.exists() {
            return Err(llmk_env::text!(
                "{} đã có, hãy chọn tên khác hoặc xoá nó trước",
                "{} already exists, choose another name or delete it first",
                path.display()
            ));
        }
    }
    let index = open(model).map_err(|err| err.to_string())?;
    let (moves, len) = plan(&index)?;
    let dir = match out.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    if let Some(free) = llmk_core::disk_free(dir)
        && free < len
    {
        return Err(llmk_env::text!(
            "ổ chứa {} còn {:.1} GiB, cần {:.1} GiB",
            "the drive holding {} has {:.1} GiB free, needs {:.1} GiB",
            out.display(),
            free as f64 / GIB,
            len as f64 / GIB
        ));
    }
    llmk_env::say!(
        "llmk: nén {} tensor Q6_K xuống Q4_K, ghi {:.1} GiB",
        "llmk: packing {} Q6_K tensors down to Q4_K, writing {:.1} GiB",
        moves.iter().filter(|m| m.pack).count(),
        len as f64 / GIB
    );
    let done = write(&index, &moves, len, &part)
        .and_then(|loss| check(&part, &index, &moves, len).map(|()| loss))
        .and_then(|loss| match fs::rename(&part, out) {
            Ok(()) => Ok(loss),
            Err(err) => Err(err.to_string()),
        });
    let loss = done.map_err(|err| {
        let _ = fs::remove_file(&part);
        llmk_env::text!(
            "không ghi được {}: {err}",
            "cannot write {}: {err}",
            out.display()
        )
    })?;
    llmk_env::show!(
        "phần nén lại lệch {:.2}% so với file cũ; {:.2} GiB -> {:.2} GiB",
        "the repacked part differs from the original file by {:.2}%; {:.2} GiB -> {:.2} GiB",
        loss * 100.,
        index.file_len as f64 / GIB,
        len as f64 / GIB
    );
    llmk_env::show!("xong: {}", "done: {}", out.display());
    Ok(())
}

/// `ffn_down_exps` và `ffn_down_shexp` cùng lớp phải cùng kiểu, nên đổi cả hai. Lớp MTP không chạy
/// khi sinh nên giữ nguyên.
fn wanted(tensor: &TensorInfo) -> bool {
    tensor.class != TensorClass::Mtp
        && tensor.ty == GgmlType::Q6K
        && (tensor.name.ends_with(".ffn_down_exps.weight")
            || tensor.name.ends_with(".ffn_down_shexp.weight"))
}

/// Tensor của file mới theo thứ tự trong file, và độ dài file mới. Chỉ nhận Q4_K_M: file có
/// `gate`, `up` nhẹ hoặc nặng hơn Q4_K là bản nén khác, chưa đo chất lượng khi thu nhỏ.
fn plan(index: &GgufIndex) -> Result<(Vec<Move<'_>>, u64), String> {
    if index.spec().arch != Some(Arch::Qwen4Exp) {
        return Err(llmk_env::tr!(
            "lệnh này chỉ dùng cho Qwen4",
            "this command only works on Qwen4"
        )
        .into());
    }
    let other = index.tensors.iter().find(|t| {
        t.class == TensorClass::Expert
            && t.ty != GgmlType::Q4K
            && !(t.ty == GgmlType::Q6K && t.name.ends_with(".ffn_down_exps.weight"))
    });
    if let Some(other) = other {
        return Err(llmk_env::text!(
            "{} kiểu {}, lệnh này chỉ dùng cho file Q4_K_M",
            "{} has type {}, this command only works on Q4_K_M files",
            other.name,
            other.ty.name()
        ));
    }
    let mut old: Vec<&TensorInfo> = index.tensors.iter().collect();
    old.sort_by_key(|t| t.offset);
    let mut at = 0u64;
    let mut moves = Vec::with_capacity(old.len());
    for old in old {
        let one = Move {
            old,
            pack: wanted(old),
            offset: at,
        };
        at = (at + one.bytes()).next_multiple_of(index.alignment);
        moves.push(one);
    }
    if !moves.iter().any(|m| m.pack) {
        return Err(llmk_env::tr!(
            "mọi expert đã là Q4_K, không còn gì để thu nhỏ",
            "every expert is already Q4_K, nothing left to shrink"
        )
        .into());
    }
    Ok((moves, index.data_start + at))
}

/// Ghi cả file mới. Trả tỉ lệ năng lượng sai số của phần nén lại.
fn write(index: &GgufIndex, moves: &[Move<'_>], len: u64, part: &Path) -> Result<f64, String> {
    let text = |err: std::io::Error| err.to_string();
    let mut from = File::open(&index.path).map_err(text)?;
    let mut head = vec![0u8; index.data_start as usize];
    from.read_exact(&mut head).map_err(text)?;
    for one in moves {
        let at = index
            .type_offset(&one.old.name)
            .ok_or(llmk_env::tr!("thiếu vị trí kiểu", "missing type offset"))?
            as usize;
        head[at..at + 4].copy_from_slice(&one.ty().id().to_le_bytes());
        head[at + 4..at + 12].copy_from_slice(&one.offset.to_le_bytes());
    }
    let mut to = BufWriter::new(File::create_new(part).map_err(text)?);
    to.write_all(&head).map_err(text)?;
    let mut at = index.data_start;
    let mut energy = [0f64; 2];
    let mut buf = Vec::new();
    for one in moves {
        pad(&mut to, &mut at, index.data_start + one.offset).map_err(text)?;
        from.seek(SeekFrom::Start(index.data_start + one.old.offset))
            .map_err(text)?;
        let mut left = one.old.nbytes as usize;
        while left > 0 {
            buf.resize(left.min(CHUNK_BLOCKS * Q6_K_BLOCK), 0);
            from.read_exact(&mut buf).map_err(text)?;
            left -= buf.len();
            if one.pack {
                let (data, sum) = repack(&buf).map_err(|err| format!("{}: {err}", one.old.name))?;
                to.write_all(&data).map_err(text)?;
                energy = [energy[0] + sum[0], energy[1] + sum[1]];
            } else {
                to.write_all(&buf).map_err(text)?;
            }
        }
        at += one.bytes();
    }
    pad(&mut to, &mut at, len).map_err(text)?;
    let file = to.into_inner().map_err(|err| err.to_string())?;
    file.sync_all().map_err(text)?;
    Ok(energy[1] / energy[0])
}

/// Ghi byte 0 tới vị trí `want`.
fn pad(to: &mut impl Write, at: &mut u64, want: u64) -> std::io::Result<()> {
    let gap = want - *at;
    *at = want;
    std::io::copy(&mut std::io::repeat(0).take(gap), to).map(|_| ())
}

/// Nén các khối Q6_K xuống Q4_K trên mọi luồng. Trả byte mới, năng lượng của số cũ và của sai số.
fn repack(old: &[u8]) -> Result<(Vec<u8>, [f64; 2]), String> {
    let old = old.as_chunks::<Q6_K_BLOCK>().0;
    let mut data = vec![0u8; old.len() * BLOCK_BYTES];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = old.len().div_ceil(threads).max(1);
    let new = data.as_chunks_mut::<BLOCK_BYTES>().0;
    let sums = std::thread::scope(|scope| {
        let jobs: Vec<_> = old
            .chunks(share)
            .zip(new.chunks_mut(share))
            .map(|(old, new)| scope.spawn(move || repack_part(old, new)))
            .collect();
        jobs.into_iter()
            .map(|job| job.join().unwrap())
            .collect::<Result<Vec<_>, _>>()
    })?;
    let sum = sums
        .iter()
        .fold([0f64; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
    Ok((data, sum))
}

fn repack_part(
    old: &[[u8; Q6_K_BLOCK]],
    new: &mut [[u8; BLOCK_BYTES]],
) -> Result<[f64; 2], String> {
    let mut energy = [0f64; 2];
    let (mut x, mut y) = ([0f32; QK_K], [0f32; QK_K]);
    for (old, new) in old.iter().zip(new) {
        dequant_block_q6_k(old, &mut x).map_err(|err| err.to_string())?;
        pack_block_q4_k(&x, new)
            .map_err(|_| llmk_env::tr!("có số không hữu hạn", "found a non-finite number"))?;
        dequant_block_q4_k(new, &mut y).map_err(|err| err.to_string())?;
        for (x, y) in x.iter().zip(y) {
            energy[0] += f64::from(*x).powi(2);
            energy[1] += f64::from(x - y).powi(2);
        }
    }
    Ok(energy)
}

/// Mở lại file mới: mục lục phải đúng kế hoạch, và đầu mỗi tensor được chép phải trùng file cũ.
fn check(part: &Path, old: &GgufIndex, moves: &[Move<'_>], len: u64) -> Result<(), String> {
    let new = open(part).map_err(|err| err.to_string())?;
    let text = |err: std::io::Error| err.to_string();
    let mut files = [
        File::open(&old.path).map_err(text)?,
        File::open(part).map_err(text)?,
    ];
    let same = new.file_len == len
        && new.data_start == old.data_start
        && new.tensors.len() == old.tensors.len()
        && new
            .tensors
            .iter()
            .zip(&old.tensors)
            .all(|(new, old)| new.name == old.name && new.dims == old.dims);
    if !same {
        return Err(llmk_env::tr!(
            "mục lục file mới không đúng",
            "the new file's index is wrong"
        )
        .into());
    }
    let mut found: Vec<&TensorInfo> = new.tensors.iter().collect();
    found.sort_by_key(|t| t.offset);
    for (one, found) in moves.iter().zip(found) {
        if (&one.old.name, one.offset, one.ty(), one.bytes())
            != (&found.name, found.offset, found.ty, found.nbytes)
        {
            return Err(llmk_env::text!(
                "{} nằm sai chỗ",
                "{} is in the wrong place",
                one.old.name
            ));
        }
        if one.pack {
            continue;
        }
        let size = one.old.nbytes.min(4096) as usize;
        let mut heads = [vec![0u8; size], vec![0u8; size]];
        for ((file, head), at) in files
            .iter_mut()
            .zip(&mut heads)
            .zip([one.old.offset, one.offset])
        {
            file.seek(SeekFrom::Start(old.data_start + at))
                .and_then(|_| file.read_exact(head))
                .map_err(text)?;
        }
        if heads[0] != heads[1] {
            return Err(llmk_env::text!(
                "{} đọc lại không khớp",
                "{} does not match when read back",
                one.old.name
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
