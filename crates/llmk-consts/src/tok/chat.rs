//! Dấu nhận trên byte UTF-8 của template gốc và các mảnh ChatML.

pub const TEMPLATE: &str = "tokenizer.chat_template";
pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV_PRIME: u64 = 0x100_0000_01b3;
pub const QWEN4: (usize, u64) = (11_670, 0xd24d_67eb_409a_8198);
pub const QWEN36: (usize, u64) = (7_816, 0x6094_bb44_7228_9b56);
/// Qwen3.5-35B-A3B chính thức của Qwen.
pub const QWEN35: (usize, u64) = (7_756, 0xf07c_510f_47fb_aca0);
/// Qwen3-30B-A3B-GGUF chính thức của Qwen.
pub const QWEN3: (usize, u64) = (4_100, 0x25c5_3352_722a_3ce6);

/// Llama-3.2-3B-Instruct-GGUF của bartowski, đúng template của Meta.
pub const LLAMA3: (usize, u64) = (3_827, 0x0ac2_9b95_38e2_befa);

/// Meta-Llama-3.1-8B-Instruct-GGUF của bartowski: như trên, ngày cố định.
pub const LLAMA31: (usize, u64) = (4_614, 0x6084_8a05_837c_e656);
pub const LLAMA31_DATE: &str = "26 Jul 2024";

/// Qwen2.5-Instruct-GGUF của bartowski, chung cho mọi cỡ.
pub const QWEN25: (usize, u64) = (2_507, 0xc2b2_7ee6_0f1b_8775);
pub const QWEN25_SYSTEM: &str =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// Mistral-7B-Instruct-v0.3-GGUF của bartowski.
pub const MISTRAL: (usize, u64) = (470, 0x8c73_4b90_b4f8_d84d);
/// gpt-oss-20b và 120b của ggml-org.
pub const OSS: (usize, u64) = (16_738, 0x5da6_6262_d54a_9064);
pub const OSS_HEAD: &str = "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: ";
pub const OSS_CHANNELS: &str =
    "# Valid channels: analysis, commentary, final. Channel must be included for every message.";
pub const OSS_RULES: &str = "# Instructions\n\n";
pub const START: &str = "<|start|>";
pub const CHANNEL: &str = "<|channel|>";
pub const MESSAGE: &str = "<|message|>";
pub const END: &str = "<|end|>";
pub const DEVELOPER: &str = "developer";
pub const ANALYSIS: &str = "analysis";
pub const FINAL: &str = "final";
pub const COMMENTARY: &str = "commentary";
/// Đứng trước kiểu nội dung trong phần đầu của một lời gọi.
pub const CONSTRAIN: &str = "<|constrain|>";
/// Kết thúc một lời gọi tool.
pub const CALL: &str = "<|call|>";
/// Dòng thêm vào sau `OSS_CHANNELS` khi có tool.
pub const OSS_TOOLS: &str =
    "\nCalls to these tools must go to the commentary channel: 'functions'.";
/// Khai báo tool trong lượt developer, trước và sau các dòng `type`.
pub const OSS_SPACE: &str = "# Tools\n\n## functions\n\nnamespace functions {\n\n";
pub const OSS_SPACE_END: &str = "} // namespace functions";
/// Phần suy nghĩ viết sẵn khi tắt suy nghĩ mà có tool. Để trống thì gpt-oss-20b gọi tool cho hơn nửa số câu hỏi
/// thường. Đổi câu này phải đo lại cả hai phía: câu khác bớt gọi thừa hơn nhưng model lại nhận là đã làm việc
/// mà không gọi tool.
pub const OSS_DECIDE: &str = "I can only see or change files, data and other systems by calling a tool. I call one if the request depends on that; otherwise I answer directly.";
/// Người nhận của một lượt và không gian tên của tool.
pub const TO: &str = "to=";
pub const FUNCTIONS: &str = "functions.";

pub const INST: &str = "[INST]";
pub const INST_END: &str = "[/INST]";

pub const HEADER: &str = "<|start_header_id|>";
pub const HEADER_END: &str = "<|end_header_id|>";
pub const EOT: &str = "<|eot_id|>";
pub const LLAMA3_CUTOFF: &str = "Cutting Knowledge Date: December 2023\nToday Date: ";
pub const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const TOOL_RESPONSE: &str = "<tool_response>";
pub const TOOL_RESPONSE_END: &str = "</tool_response>";
pub const TOOL_CALL: &str = "<tool_call>";
pub const TOOL_CALL_END: &str = "</tool_call>";
pub const SYSTEM: &str = "system";
pub const TOOL: &str = "tool";
pub const USER: &str = "user";
pub const ASSISTANT: &str = "assistant";
pub const LF: &str = "\n";
pub const DOUBLE_LF: &str = "\n\n";

/// Khai báo tool trong lượt system đầu của Qwen4, chia ở các thẻ `<tool_call>`.
pub const TOOLS_HEAD: &str = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
pub const TOOLS_TAIL: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
pub const TOOLS_FORMAT: &str = "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

/// Các mảnh của một lần gọi, giữa hai thẻ `<tool_call>`. Mảnh đầu gồm cả xuống dòng sau thẻ mở.
pub const FUNCTION: &str = "\n<function";
pub const FUNCTION_END: &str = "</function>";
pub const PARAMETER: &str = "<parameter=";
pub const PARAMETER_END: &str = "</parameter>";

/// Khai báo tool của Qwen3.5 và Qwen3.6. Mỗi tool đứng sau một xuống dòng; phần luật chia ở hai thẻ
/// `<tool_call>`, `</tool_call>` thay phiên nhau.
pub const QWEN36_HEAD: &str = "\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
pub const QWEN36_RULES: [&str; 5] = [
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n",
    "\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n",
    "\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ",
    "",
    " XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
];

/// Khai báo tool của Qwen2.5 và Qwen3, chia ở các thẻ `<tool_call>` (câu hướng dẫn cũng nhắc hai thẻ này). Mỗi tool đứng sau một xuống dòng.
pub const HERMES_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
pub const HERMES_TAIL: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within ";
pub const HERMES_TAGS: &str = " XML tags:\n";
pub const HERMES_FORMAT: &str =
    "\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n";

/// Khai báo tool của Llama 3.1 và 3.2, đứng trước câu hỏi đầu.
pub const LLAMA_TOOLS: &str = "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n";
pub const LLAMA_ENV: &str = "Environment: ipython\n";
/// Vai của kết quả tool.
pub const IPYTHON: &str = "ipython";
pub const PYTHON_TAG: &str = "<|python_tag|>";

pub const TOOLS_LIST: &str = "[AVAILABLE_TOOLS]";
pub const TOOLS_LIST_END: &str = "[/AVAILABLE_TOOLS]";
pub const TOOL_CALLS: &str = "[TOOL_CALLS]";
pub const TOOL_RESULTS: &str = "[TOOL_RESULTS]";
pub const TOOL_RESULTS_END: &str = "[/TOOL_RESULTS]";
/// Mã lời gọi của Mistral dài đúng chừng này chữ và số.
pub const CALL_ID: usize = 9;

pub const SYSTEM_XHIGH: &str = "Reasoning effort is set to xhigh.";
pub const SYSTEM_HIGH: &str = "Reasoning effort is set to high.";
pub const SYSTEM_LOW: &str = "Reasoning effort is set to low.";
pub const SYSTEM_OFF: &str = "Reasoning effort is set to off.";
