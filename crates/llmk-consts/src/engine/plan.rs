pub mod bytes {
    pub const GIB: u64 = 1 << 30;

    pub const MIB: u64 = 1 << 20;

    pub const KIB: u64 = 1 << 10;
}

pub mod estimate {
    pub const NANOS_PER_SEC: u128 = 1_000_000_000;
}

pub mod file {
    pub const TOKEN_ROWS: u64 = 1;

    pub const NGRAM_ROWS: u64 = 16;
}

pub mod perf {
    pub const NANOS: u128 = 1_000_000_000;
}
