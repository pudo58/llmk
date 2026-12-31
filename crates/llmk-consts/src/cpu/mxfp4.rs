/// Byte một khối 32 số.
pub const BLOCK: usize = 17;

/// Hai lần giá trị của từng mã FP4 (1 bit dấu, 2 bit mũ, 1 bit lẻ).
pub const VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
