#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    I8,
    I16,
    I32,
    I64,
    F64,
    BF16,
    Mxfp4,
}

impl GgmlType {
    pub fn from_u32(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            30 => Self::BF16,
            39 => Self::Mxfp4,
            _ => return None,
        })
    }

    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::BF16 => 30,
            Self::Mxfp4 => 39,
        }
    }

    /// Số phần tử trong một khối, và số byte của khối đó.
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Mxfp4 => (32, 17),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::I8 => (1, 1),
            Self::I16 => (1, 2),
            Self::I32 => (1, 4),
            Self::I64 | Self::F64 => (1, 8),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q8_1 => "q8_1",
            Self::Q2K => "q2_k",
            Self::Q3K => "q3_k",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
            Self::Q8K => "q8_k",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::BF16 => "bf16",
            Self::Mxfp4 => "mxfp4",
        }
    }
}

pub fn tensor_nbytes(ty: GgmlType, dims: &[u64]) -> Result<u64, String> {
    let mut n = 1u64;
    for dim in dims {
        if *dim == 0 {
            return Err(llmk_env::tr!("chiều bằng 0", "a dimension is 0").into());
        }
        n = n.checked_mul(*dim).ok_or_else(|| {
            llmk_env::tr!("tràn số phần tử", "element count overflows").to_string()
        })?;
    }
    let (block, bytes) = ty.block();
    if block > 1
        && !dims
            .first()
            .is_some_and(|width| width.is_multiple_of(block))
    {
        return Err(llmk_env::text!(
            "chiều đầu phải chia hết cho khối {block}",
            "first dimension must be a multiple of block size {block}"
        ));
    }
    (n / block)
        .checked_mul(bytes)
        .ok_or_else(|| llmk_env::tr!("tràn số byte", "byte count overflows").to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_blocks_cannot_span_rows() {
        assert!(tensor_nbytes(GgmlType::Q4K, &[128, 2]).is_err());
        assert!(tensor_nbytes(GgmlType::Q8_0, &[16, 4]).is_err());
        assert_eq!(tensor_nbytes(GgmlType::Q4K, &[256, 2]).unwrap(), 288);
    }

    #[test]
    fn q4k_block_is_144_bytes() {
        assert_eq!(tensor_nbytes(GgmlType::Q4K, &[256]).unwrap(), 144);
        assert_eq!(tensor_nbytes(GgmlType::Q8_0, &[32]).unwrap(), 34);
        assert_eq!(tensor_nbytes(GgmlType::BF16, &[4]).unwrap(), 8);
    }
}
