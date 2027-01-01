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
            Self::Io(err) => llmk_env::put!(f, "đọc GGUF: {err}", "reading GGUF: {err}"),
            Self::Magic => llmk_env::put!(f, "không phải file GGUF", "not a GGUF file"),
            Self::Version(v) => llmk_env::put!(
                f,
                "chỉ đọc GGUF phiên bản 3, gặp {v}",
                "only GGUF version 3 can be read, found {v}"
            ),
            Self::Utf8 => {
                llmk_env::put!(f, "chuỗi GGUF không phải UTF-8", "GGUF string is not UTF-8")
            }
            Self::MissingMeta(key) => llmk_env::put!(f, "thiếu khoá {key}", "missing key {key}"),
            Self::ExpectedStringArray(key) => llmk_env::put!(
                f,
                "{key} không phải mảng chuỗi",
                "{key} is not a string array"
            ),
            Self::SkippedStringArray(key) => llmk_env::put!(
                f,
                "đã bỏ qua mảng {key} khi mở",
                "array {key} was skipped when the file was opened"
            ),
            Self::StringLength { key, index } => llmk_env::put!(
                f,
                "độ dài {key}[{index}] vượt biên",
                "length of {key}[{index}] is out of bounds"
            ),
            Self::StringCount { key, expected, got } => {
                llmk_env::put!(
                    f,
                    "{key} có {got} chuỗi, cần {expected}",
                    "{key} has {got} strings, needs {expected}"
                )
            }
            Self::TrailingBytes { key, extra } => llmk_env::put!(
                f,
                "{key} thừa {extra} byte",
                "{key} has {extra} trailing bytes"
            ),
            Self::Alignment(v) => llmk_env::put!(
                f,
                "alignment {v} không dùng được",
                "alignment {v} cannot be used"
            ),
            Self::UnknownType { name, type_id } => {
                llmk_env::put!(
                    f,
                    "tensor {name} có dtype {type_id} chưa được kernel đọc",
                    "tensor {name} has dtype {type_id}, which no kernel reads yet"
                )
            }
            Self::BadShape { name, detail } => write!(f, "tensor {name}: {detail}"),
            Self::Overflow => {
                llmk_env::put!(f, "kích thước tensor bị tràn số", "tensor size overflows")
            }
            Self::Overlap { a, b } => llmk_env::put!(
                f,
                "tensor {a} và {b} chồng byte",
                "tensors {a} and {b} overlap"
            ),
            Self::OutOfFile { name } => llmk_env::put!(
                f,
                "tensor {name} nằm ngoài file",
                "tensor {name} lies outside the file"
            ),
            Self::Duplicate(name) => llmk_env::put!(
                f,
                "tensor {name} bị lặp tên",
                "tensor name {name} is duplicated"
            ),
            Self::Limit(msg) => llmk_env::put!(
                f,
                "file vượt giới hạn đọc: {msg}",
                "file exceeds a read limit: {msg}"
            ),
            Self::DataLen { name, got, expect } => {
                llmk_env::put!(
                    f,
                    "tensor {name} có {got} byte dữ liệu, dtype cần {expect}",
                    "tensor {name} has {got} bytes of data, its dtype needs {expect}"
                )
            }
        }
    }
}

impl std::error::Error for GgufError {}
