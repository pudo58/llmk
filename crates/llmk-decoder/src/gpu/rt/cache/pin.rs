//! Ghim một ma trận dense lên card theo dạng kế hoạch đã chọn (`weight_plan::DevForm`).

use super::*;

/// Cấp phát và chép `raw` theo `mat.form`; trả dạng kernel và con trỏ. Lỗi giữa chừng thì
/// giải phóng phần đã cấp.
pub(super) fn upload_mat(
    dev: &mut Device,
    mat: &MatSpec,
    raw: &[u8],
    place: Option<u64>,
) -> Result<(DevKind, u64), GpuError> {
    let bytes = mat.bytes;
    let (kind, ptr) = if mat.form == DevForm::F32 {
        if raw.len() != bytes as usize {
            return Err(GpuError::msg(llmk_env::text!(
                "{} không phải f32 đủ hàng",
                "{} is not f32 with enough rows",
                mat.name
            )));
        }
        let ptr = dev.alloc(bytes as usize)?;
        if let Err(err) = dev.upload(ptr, raw) {
            dev.free_ptr(ptr);
            return Err(err);
        }
        (DevKind::F32, ptr)
    } else if matches!(mat.form, DevForm::Q4 | DevForm::Q6 | DevForm::Q8) {
        let ptr = match place {
            Some(ptr) => ptr,
            None => dev.alloc(bytes as usize)?,
        };
        if let Err(err) = dev.upload(ptr, raw) {
            if place.is_none() {
                dev.free_ptr(ptr);
            }
            return Err(err);
        }
        if bytes >= 64 * 1024 * 1024 {
            llmk_env::say!(
                "llmk: GPU nạp {} ({:.2} GiB)",
                "llmk: GPU loading {} ({:.2} GiB)",
                mat.name,
                bytes as f64 / (1u64 << 30) as f64
            );
            let _ = std::io::stderr().flush();
        }
        let kind = match mat.form {
            DevForm::Q4 => DevKind::Q4,
            DevForm::Q6 => DevKind::Q6,
            _ => DevKind::Q8,
        };
        (kind, ptr)
    } else {
        if bytes >= 64 * 1024 * 1024 {
            llmk_env::say!("llmk: GPU giải {}", "llmk: GPU unpacking {}", mat.name);
            let _ = std::io::stderr().flush();
        }
        let packed = pack_f16(mat.ty, raw, mat.rows, mat.cols).map_err(GpuError::msg)?;
        let need = packed.len().saturating_mul(2);
        let ptr = dev.alloc(need)?;
        if let Err(err) = dev.upload(ptr, u16_bytes(&packed)) {
            dev.free_ptr(ptr);
            return Err(err);
        }
        (DevKind::F16, ptr)
    };
    Ok((kind, ptr))
}
