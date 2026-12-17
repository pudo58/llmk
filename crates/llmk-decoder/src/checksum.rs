//! Checksum FNV-1a trên bits FP32 cho fixture golden.

pub fn f32_checksum(data: &[f32]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001b3;
    data.iter().fold(FNV_OFFSET, |hash, value| {
        hash.wrapping_mul(FNV_PRIME)
            .wrapping_add(value.to_bits() as u64)
    })
}
