use super::*;
use crate::args::Auto;

fn job(ctx: u32, max_new: u32) -> Job {
    Job {
        model: "m".into(),
        force_ids: None,
        ctx,
        max_new,
        ram: 0,
        state: 0,
        gpu: false,
        tuned: false,
        tune_file: None,
        auto: Auto {
            ram: true,
            gpu: true,
            ctx: ctx == 0,
            max_new: max_new == 0,
        },
    }
}

fn sized(ctx: u32, max_new: u32, turn: Option<Turn>) -> (u32, u32) {
    let mut job = job(ctx, max_new);
    sizes(&mut job, turn);
    (job.ctx, job.max_new)
}

#[test]
fn context_covers_prompt_and_new_tokens() {
    let turn = Some(Turn {
        prompt: 500,
        new: 1024,
    });
    assert_eq!(sized(0, 0, turn), (1536, 1024));
    assert_eq!(sized(0, 12, turn), (512, 12));
    assert_eq!(sized(4096, 0, turn), (4096, 1024));
    // Ngữ cảnh người dùng đặt không bị vượt; prompt dài hơn ngữ cảnh để runtime báo lỗi.
    assert_eq!(sized(600, 0, turn), (600, 100));
    assert_eq!(sized(100, 0, turn), (100, 1));
    assert_eq!(sized(4096, 7, turn), (4096, 7));
}

#[test]
fn serve_gets_a_context_without_a_prompt() {
    assert_eq!(sized(0, 0, None), (SERVE_CTX, 0));
    assert_eq!(sized(64, 0, None), (64, 0));
}

#[test]
fn failed_wide_probe_keeps_the_working_budget() {
    let base = AutoRam {
        budget: 100,
        mode: ExpertMode::Preload,
        over: 0,
        missing: 0,
        machine_fits: true,
    };
    let lru = AutoRam {
        mode: ExpertMode::Lru,
        ..base
    };
    assert_eq!(
        wider(base, 4, 32, |_| Err(Stop::Data(String::new()))),
        (base, 4)
    );
    assert_eq!(wider(lru, 4, 32, |_| panic!()), (lru, 4));
    assert_eq!(wider(base, 4, 32, |_| Ok(lru)), (base, 4));
    assert_eq!(wider(base, 4, 32, |_| Ok(base)), (base, 32));
}

#[test]
fn advice_matches_the_machine() {
    let got = |mode, over: u64, missing: u64, machine_fits| AutoRam {
        budget: 22 << 30,
        mode,
        over: over << 30,
        missing: missing << 30,
        machine_fits,
    };
    assert_eq!(advice(&got(ExpertMode::Preload, 0, 0, true)), None);
    let tight = advice(&got(ExpertMode::Preload, 2, 0, true)).unwrap();
    assert!(tight.contains("2.0 GiB") && tight.contains("đóng bớt"));
    let busy = advice(&got(ExpertMode::Lru, 0, 3, true)).unwrap();
    assert!(busy.contains("đóng ứng dụng") && busy.contains("3.0 GiB"));
    let small = advice(&got(ExpertMode::Lru, 0, 9, false)).unwrap();
    assert!(small.contains("lượng tử nhỏ hơn"));
}
