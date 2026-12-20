use std::fmt;
use std::io;

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    Magic,
    Version(u32),
    Utf8,
    MissingMeta(String),
    ExpectedStringArray(String),
    SkippedStringArray(String),
    StringLength {
        key: String,
        index: u64,
    },
    StringCount {
        key: String,
        expected: u64,
        got: u64,
    },
    TrailingBytes {
        key: String,
        extra: usize,
    },
    Alignment(u64),
    UnknownType {
        name: String,
        type_id: u32,
    },
    BadShape {
        name: String,
        detail: String,
    },
    Overflow,
    Overlap {
        a: String,
        b: String,
    },
    OutOfFile {
        name: String,
    },
    Duplicate(String),
    Limit(String),
    DataLen {
        name: String,
        got: usize,
        expect: u64,
    },
}

impl From<io::Error> for GgufError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "đọc GGUF: {err}"),
            Self::Magic => write!(f, "không phải file GGUF"),
            Self::Version(v) => write!(f, "chỉ đọc GGUF phiên bản 3, gặp {v}"),
            Self::Utf8 => write!(f, "chuỗi GGUF không phải UTF-8"),
            Self::MissingMeta(key) => write!(f, "thiếu khoá {key}"),
            Self::ExpectedStringArray(key) => write!(f, "{key} không phải mảng chuỗi"),
            Self::SkippedStringArray(key) => write!(f, "đã bỏ qua mảng {key} khi mở"),
            Self::StringLength { key, index } => write!(f, "độ dài {key}[{index}] vượt biên"),
            Self::StringCount { key, expected, got } => {
                write!(f, "{key} có {got} chuỗi, cần {expected}")
            }
            Self::TrailingBytes { key, extra } => write!(f, "{key} thừa {extra} byte"),
            Self::Alignment(v) => write!(f, "alignment {v} không dùng được"),
            Self::UnknownType { name, type_id } => {
                write!(f, "tensor {name} có dtype {type_id} chưa được kernel đọc")
            }
            Self::BadShape { name, detail } => write!(f, "tensor {name}: {detail}"),
            Self::Overflow => write!(f, "kích thước tensor bị tràn số"),
            Self::Overlap { a, b } => write!(f, "tensor {a} và {b} chồng byte"),
            Self::OutOfFile { name } => write!(f, "tensor {name} nằm ngoài file"),
            Self::Duplicate(name) => write!(f, "tensor {name} bị lặp tên"),
            Self::Limit(msg) => write!(f, "file vượt giới hạn đọc: {msg}"),
            Self::DataLen { name, got, expect } => {
                write!(f, "tensor {name} có {got} byte dữ liệu, dtype cần {expect}")
            }
        }
    }
}

impl std::error::Error for GgufError {}
