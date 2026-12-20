//! Dấu nhận trên byte UTF-8 của template gốc và các mảnh ChatML.

pub const TEMPLATE: &str = "tokenizer.chat_template";
pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV_PRIME: u64 = 0x100_0000_01b3;
pub const QWEN4: (usize, u64) = (11_670, 0xd24d_67eb_409a_8198);
pub const QWEN36: (usize, u64) = (7_816, 0x6094_bb44_7228_9b56);

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const TOOL_RESPONSE: &str = "<tool_response>";
pub const TOOL_RESPONSE_END: &str = "</tool_response>";
pub const SYSTEM: &str = "system";
pub const USER: &str = "user";
pub const ASSISTANT: &str = "assistant";
pub const LF: &str = "\n";
pub const DOUBLE_LF: &str = "\n\n";

pub const SYSTEM_XHIGH: &str = "Reasoning effort is set to xhigh.";
pub const SYSTEM_HIGH: &str = "Reasoning effort is set to high.";
pub const SYSTEM_LOW: &str = "Reasoning effort is set to low.";
pub const SYSTEM_OFF: &str = "Reasoning effort is set to off.";
