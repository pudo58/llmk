use llmk_consts::cli::print::{GIB, MIB};
use llmk_core::{
    ExpertMode, ExpertUnit, FilePlan, GgufIndex, PreloadRank, ProbeReport, TensorClass,
    bandwidths_from_probe, plan_token_estimate,
};
use llmk_decoder::Finish;

pub(crate) fn print_probe(report: &ProbeReport) {
    let features = &report.features;
    println!("avx2: {}", yes(features.avx2));
    println!("fma: {}", yes(features.fma));
    println!("f16c: {}", yes(features.f16c));
    println!("avx_vnni: {}", yes(features.avx_vnni));
    println!("rss_mib: {:.1}", report.memory.rss_bytes as f64 / MIB);
    println!(
        "available_mib: {:.1}",
        report.memory.available_bytes as f64 / MIB
    );
    println!("ram_read_1t_gib_s: {:.2}", report.ram_read_1t / GIB);
    println!("ram_read_mt_gib_s: {:.2}", report.ram_read_mt / GIB);
    match &report.disk {
        Ok(disk) => {
            println!("disk_seq_mib_s: {:.1}", disk.sequential / MIB);
            println!("disk_rand_mib_s: {:.1}", disk.random / MIB);
        }
        Err(err) => println!("disk_error: {err}"),
    }
}

pub(crate) fn print_tensors(index: &GgufIndex) {
    println!("path: {}", index.path.display());
    println!("version: {}", index.version);
    println!("alignment: {}", index.alignment);
    println!("file_mib: {:.2}", index.file_len as f64 / MIB);
    println!("data_start: {}", index.data_start);
    for class in [
        TensorClass::Resident,
        TensorClass::Expert,
        TensorClass::Gather,
        TensorClass::Ngram,
        TensorClass::Mtp,
        TensorClass::Vision,
    ] {
        let (count, bytes) = index
            .tensors
            .iter()
            .filter(|t| t.class == class)
            .fold((0u64, 0u64), |(n, b), t| (n + 1, b + t.nbytes));
        println!("{}: {count} tensor, {}", class.name(), fmt_bytes(bytes));
    }
    println!("name\tclass\ttype\tdims\tbytes\toffset");
    let mut tensors = index.tensors.iter().collect::<Vec<_>>();
    tensors.sort_by_key(|tensor| tensor.offset);
    for tensor in tensors {
        let dims = tensor
            .dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("x");
        println!(
            "{}\t{}\t{}\t{dims}\t{}\t{}",
            tensor.name,
            tensor.class.name(),
            tensor.ty.name(),
            tensor.nbytes,
            tensor.offset
        );
    }
}

pub(crate) fn print_plan(
    index: &GgufIndex,
    ram: u64,
    state: u64,
    plan: &FilePlan,
    probe: Option<&ProbeReport>,
) {
    println!("path: {}", index.path.display());
    println!("ram_budget: {}", fmt_bytes(ram));
    println!("state_bytes: {}", fmt_bytes(state));
    println!("ngram: {}", fmt_bytes(plan.decision.ngram_bytes));
    println!(
        "ngram_cache: {}",
        fmt_bytes(plan.decision.ngram_cache_bytes)
    );
    println!("shortfall: {}", fmt_bytes(plan.decision.shortfall_bytes));
    println!(
        "expert_shortfall: {}",
        fmt_bytes(plan.decision.expert_shortfall_bytes)
    );
    match plan.decision.mode {
        ExpertMode::Preload => println!("expert_mode: preload"),
        ExpertMode::Lru => println!("expert_mode: lru"),
    }
    println!("expert_slots: {}", plan.decision.slots);
    println!("row_bytes_per_token: {}", plan.row_bytes_per_token);
    match plan.support_bytes_per_token {
        Some(bytes) => println!("support_bytes_per_token: {}", fmt_bytes(bytes)),
        None => println!("support_bytes_per_token: thiếu metadata expert để biết phần giá"),
    }
    println!(
        "expert_unit: {}",
        match plan.unit {
            ExpertUnit::PerExpert => "metadata",
            ExpertUnit::PerTensor => "tensor",
        }
    );
    match plan.expert_read_if_all_miss {
        Some(bytes) => println!("expert_read_if_all_miss: {}", fmt_bytes(bytes)),
        None => println!(
            "expert_read_if_all_miss: thiếu metadata block_count, expert_count hoặc expert_used_count"
        ),
    }
    println!("can_run: {}", yes(plan.decision.can_run()));
    print_plan_token_estimate(index, plan, ram, probe);
}

fn print_plan_token_estimate(
    index: &GgufIndex,
    plan: &FilePlan,
    ram: u64,
    probe: Option<&ProbeReport>,
) {
    let Some(report) = probe else {
        println!("token_time_estimate: chạy kèm probe (mặc định trên `llmk plan`)");
        return;
    };
    let random = match &report.disk {
        Ok(disk) => disk.random,
        Err(err) => {
            println!("disk_error: {err}");
            println!("token_time_estimate: bỏ qua vì không đo được đĩa");
            return;
        }
    };
    let Some(bw) = bandwidths_from_probe(report.ram_read_mt / GIB, random) else {
        println!("token_time_estimate: băng thông RAM hoặc SSD không hợp lệ");
        return;
    };
    println!(
        "bandwidth_ram_gib_s: {:.2}",
        bw.ram_bytes_per_sec as f64 / GIB
    );
    println!(
        "bandwidth_ssd_mib_s: {:.1}",
        bw.ssd_bytes_per_sec as f64 / MIB
    );
    let Some(est) = plan_token_estimate(index, plan, ram, bw) else {
        println!(
            "token_time_estimate: cần metadata MoE PerExpert (block_count, expert_count, expert_used_count)"
        );
        return;
    };
    if let Some(tps) = est.tokens_per_sec_lower_all_hit {
        println!("tokens_per_sec_lower_all_hit: {tps}");
    }
    if let Some(tps) = est.tokens_per_sec_lower_all_miss {
        println!("tokens_per_sec_lower_all_miss: {tps}");
    }
    let show = |label: &str, range: Option<(u64, u64)>| match range {
        Some((lo, hi)) => println!("{label}: {lo}..={hi}"),
        None => println!("{label}: không đạt 1 token/giây"),
    };
    show(
        "feasible_misses_at_1s_budget",
        est.feasible_misses_budget_at_1s,
    );
    show(
        "feasible_misses_at_1s_bound",
        est.feasible_misses_bound_at_1s,
    );
    show(
        "feasible_misses_at_1s_device_swap",
        est.feasible_misses_swap_at_1s,
    );
    if let Some(gain) = est.overlap_gain_all_miss_nanos {
        println!("overlap_gain_all_miss_ms: {:.3}", gain as f64 / 1_000_000.0);
    }
    if let Some(rank) = est.preload_rank {
        let label = match rank {
            PreloadRank::UniqueMinimum => "preload_unique_minimum",
            PreloadRank::Tied => "preload_tied",
            PreloadRank::DoesNotFit => "preload_does_not_fit",
            PreloadRank::SsdFaster => "ssd_faster_than_ram",
        };
        println!("preload_rank: {label}");
    }
}

fn fmt_bytes(bytes: u64) -> String {
    format!("{bytes} ({:.2} GiB)", bytes as f64 / GIB)
}

pub(crate) fn print_vram(report: &llmk_decoder::VramReport) {
    println!("vram_name: {}", report.name);
    println!("vram_total: {}", fmt_bytes(report.total_bytes));
    println!("vram_free: {}", fmt_bytes(report.free_bytes));
    println!("vram_pinned: {}", fmt_bytes(report.pinned_bytes));
    println!("vram_expert_slot: {}", fmt_bytes(report.expert_slot_bytes));
    match report.mode {
        ExpertMode::Preload => println!("vram_expert_mode: preload"),
        ExpertMode::Lru => println!("vram_expert_mode: lru"),
    }
    println!("vram_expert_slots: {}", report.slots);
    println!("vram_ngram_cache: {}", report.ngram_cache_bytes);
    println!("vram_shortfall: {}", fmt_bytes(report.shortfall_bytes));
    println!(
        "vram_expert_shortfall: {}",
        fmt_bytes(report.expert_shortfall_bytes)
    );
    println!("vram_can_run: {}", yes(report.refusal().is_none()));
    if let Some(split) = report.split {
        let [attn, ffn] = split.home;
        println!(
            "vram_layers: attention {attn}, ffn {ffn}, of {}",
            split.layers
        );
        println!("vram_layer_bytes: {}", fmt_bytes(split.bytes));
    }
    println!("vram_note: chưa trừ KV trên card, phần này lớn dần theo số token");
}

fn yes(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

pub(crate) fn print_help() {
    println!(
        "\
llmk {}
Runtime suy luận Qwen4, Qwen3.6, Qwen3, Qwen2.5, Llama 3, Mistral và gpt-oss (GGUF): planner, cache expert, greedy decode, CPU và CUDA.

Chạy nhanh, llmk tự chọn card, RAM và ngữ cảnh cho máy này:
  llmk run --chat --model MODEL --prompt \"Xin chào\"
  llmk api --model MODEL
  llmk serve --model MODEL
  llmk plan --model MODEL

  llmk probe [--ssd-file-mib 1024]
  llmk tensors --model MODEL
  llmk shrink --model MODEL --out FILE
  llmk plan --model MODEL [--ctx 4096] [--state 256MiB] [--ssd-file-mib 1024] [MÁY]
  llmk tokenize --model MODEL (--prompt TEXT | --prompt-file FILE) [--special literal|user|all | --chat] [--json]
  llmk detokenize --model MODEL --ids-file IDS [--show-special] [--strict]
  llmk run --model MODEL PROMPT [--ctx 4096] [--max-new 128] [--state 256MiB] [MÁY]
  llmk bench --model MODEL PROMPT [--ctx 4096] [--max-new 128] [--state 256MiB] [MÁY] [--json]
  llmk bench --model MODEL --gate-list FILE --ctx 4352 --max-new 32 --ram 24GiB [--gpu] [--gate-warm]
  llmk tune --model MODEL PROMPT [--ctx 4096] [--max-new 128] [MÁY] [--repeats 3] [--min-gain 3] [--try TÊN=GIÁ_TRỊ] [--tune-file FILE]
  llmk serve --model MODEL [--ctx N] [--state 256MiB] [MÁY]
  llmk api --model MODEL [--port 8080] [--ctx N] [--thinking on|off] [--effort xhigh|high|low] [--state 256MiB] [MÁY]

MÁY là [--ram 24GiB|auto] [--gpu | --cpu]. Bỏ trống thì llmk dùng card nếu card chạy được model,
và lấy mức RAM nhỏ nhất nạp hết model. Đặt --ram bằng số thì phải thêm --gpu mới dùng card.

PROMPT là đúng một trong --ids-file IDS, --prompt TEXT hoặc --prompt-file FILE.
Văn bản bắt đầu bằng -- phải dùng --prompt-file. Tệp UTF-8 giữ nguyên BOM và xuống dòng.
Văn bản raw dùng --special literal|user|all, mặc định literal. user nhận tên loại 4, all nhận cả loại 3.
run, bench, tune và tokenize với văn bản nhận --chat [--system TEXT] [--thinking on|off] [--effort xhigh|high|low].
Chat một lượt luôn mã hoá nội dung literal, không nhận --special.
Mặc định bật thinking. Chỉ Qwen4 đổi được mức high và chỉ khi bật thinking.
run --chat ẩn đến hết </think>. Dùng --show-thinking để xem hoặc --thinking off để tắt.
run --chat --json tách thinking khỏi text và giữ toàn bộ token_ids.
Ví dụ: llmk run --chat --model MODEL --prompt \"Xin chào\" --thinking off
run in phần mới sinh trước EOS (--output text), --output ids in toàn dãy, --json in cả hai.
--show-special hiện tên token đặc biệt. detokenize --strict báo lỗi nếu UTF-8 không hợp lệ.
Với --ids-file, run in mỗi ID một dòng. bench luôn in JSON toàn dãy, thời gian trên stderr.
tune mã hoá văn bản một lần rồi dùng lại ID cho mọi lượt đo.
--gate-list chỉ nhận ID.
run và bench nhận [--force-ids FILE] gồm đúng max-new ID thay cho lựa chọn greedy.
--gate-list đọc TSV gồm đường dẫn prompt, ID ép, dump mới. --gate-warm giữ cache expert giữa các mục.
run, bench, serve và api nhận thêm [--tuned] [--tune-file FILE] để dùng cấu hình đã lưu bởi tune.
Khi llmk tự chọn RAM thì cấu hình tune đúng máy này được áp luôn.
api mở trang chat tại http://127.0.0.1:8080 và API chat theo chuẩn OpenAI tại /v1, chỉ nhận kết nối từ máy này.
--thinking và --effort là mặc định khi yêu cầu không nói gì.
shrink chỉ dùng cho Qwen4 Q4_K_M: nén expert Q6_K xuống Q4_K, ghi ra file mới nhỏ hơn và chạy nhanh hơn. File cũ giữ nguyên.
serve đọc từng dòng stdin sau khi mở model và in ready:
  gen MAX_NEW ID ID ...        -> ok ID ... | stopped ID ... | err LÝ DO
  text MAX_NEW PAYLOAD         -> ok-text TEXT | stopped-text TEXT | err LÝ DO
  chat MAX_NEW on|off PAYLOAD  -> ok-text TEXT | stopped-text TEXT | err LÝ DO
  stop dừng các yêu cầu trước đó chưa xong. quit thoát.
text và chat dùng một dấu cách giữa các trường, giữ khoảng trắng trong PAYLOAD.
PAYLOAD và TEXT dùng bốn escape \\n \\r \\t \\\\.",
        env!("CARGO_PKG_VERSION")
    );
}

pub(crate) fn eprint_help() {
    eprintln!("chạy `llmk` để xem các lệnh");
}

pub(crate) fn print_token_ids(ids: &[u32], json: bool) {
    if json {
        let body = crate::ids::format_ids(ids, ",");
        println!("{{\"token_ids\":[{body}]}}");
    } else {
        for id in ids {
            println!("{id}");
        }
    }
}

/// `llmk bench`: tốc độ prefill và sinh token, không gồm mở model và nạp expert.
pub(crate) fn eprint_timing(timing: &llmk_decoder::DecodeTiming) {
    use std::io::Write;
    let rate = |n: u32, secs: f64| if secs > 0.0 { f64::from(n) / secs } else { 0.0 };
    // stderr đã đóng thì bỏ qua, `eprintln!` sẽ panic.
    let mut stderr = std::io::stderr().lock();
    let _ = writeln!(
        stderr,
        "prefill: {} token trong {:.2}s ({:.2} token/s)",
        timing.prefill_tokens,
        timing.prefill_secs,
        rate(timing.prefill_tokens, timing.prefill_secs)
    );
    let _ = writeln!(
        stderr,
        "generate: {} token trong {:.2}s ({:.2} token/s)",
        timing.gen_tokens,
        timing.gen_secs,
        rate(timing.gen_tokens, timing.gen_secs)
    );
    let finish = match timing.finish {
        Finish::MaxNew => "max-new",
        Finish::End => "eos",
        Finish::Ctx => "ctx",
        Finish::Stopped => "stop",
    };
    let _ = writeln!(stderr, "finish: {finish}");
}
