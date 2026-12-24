use super::*;

const LAYERS: usize = 2;
const EXPERTS: usize = 64;

/// Hỏi 40 token dùng expert `ask`, trả lời 100 token dùng expert `answer`.
fn talk(habit: &mut Habit, ask: [u32; 2], answer: &[u32]) -> bool {
    habit.recent.fill(0.0);
    read(habit, ask);
    habit.open = Some((habit.trace(), vec![0; habit.recent.len()]));
    for _ in 0..100 {
        for layer in 0..LAYERS {
            habit.step(layer, answer);
        }
    }
    habit.learn(100)
}

fn read(habit: &mut Habit, ask: [u32; 2]) {
    for _ in 0..40 {
        for layer in 0..LAYERS {
            // Expert 0 câu nào cũng dùng.
            habit.step(layer, &[0, ask[0], ask[1]]);
        }
    }
}

fn hottest(habit: &mut Habit, n: usize) -> Vec<u32> {
    let order = habit.rank(0.0).unwrap();
    let mut ids: Vec<u32> = order.iter().rev().take(n).map(|key| key.expert).collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

#[test]
fn a_similar_question_brings_back_the_experts_of_its_answer() {
    let mut habit = Habit::new(LAYERS, EXPERTS);
    read(&mut habit, [1, 2]);
    assert!(
        habit.rank(0.0).is_none(),
        "chưa học gì thì để nguyên cách cũ"
    );
    assert!(talk(&mut habit, [1, 2], &[10, 11]));
    assert!(talk(&mut habit, [3, 4], &[20, 21]));
    assert_eq!(habit.notes.len(), 2);

    habit.recent.fill(0.0);
    read(&mut habit, [3, 4]);
    assert_eq!(hottest(&mut habit, 4), [20, 21]);
    // Câu lạ thì expert của chính nó đứng đầu.
    habit.recent.fill(0.0);
    read(&mut habit, [30, 31]);
    assert_eq!(hottest(&mut habit, 6), [0, 30, 31]);
    assert!(habit.rank(SURE).is_none());

    // Cùng loại câu hỏi thì sửa note cũ, không thêm.
    let ids: Vec<u32> = (40..52).collect();
    assert!(talk(&mut habit, [5, 6], &ids[..11]));
    assert!(talk(&mut habit, [5, 6], &ids[1..]));
    assert_eq!(habit.notes.len(), 3);
    let note = &habit.notes[2];
    assert_eq!([40, 41, 51].map(|i| note.answer[i]), [50, 100, 50]);
    // Hỏi giống mà trả lời khác hẳn thì là loại khác.
    assert!(talk(&mut habit, [5, 6], &[30, 31]));
    assert_eq!(habit.notes.len(), 4);
}

#[test]
fn short_answers_and_forgotten_topics() {
    let mut habit = Habit::new(LAYERS, EXPERTS);
    assert!(!habit.learn(500), "chưa mở câu hỏi nào");
    habit.open = Some((habit.trace(), vec![1; habit.recent.len()]));
    assert!(!habit.learn(ANSWER_MIN - 1));
    // Loại câu hỏi lâu không gặp nhất nhường chỗ.
    for i in 0..NOTES as u32 + 1 {
        talk(&mut habit, [1 + i % 60, 1 + (i * 7 + 3) % 60], &[5, 6]);
    }
    assert!(habit.notes.len() <= NOTES);
    assert!(habit.notes.iter().any(|note| note.used == habit.clock));
}

#[test]
fn the_file_round_trips_and_rejects_strangers() {
    let mut habit = Habit::new(LAYERS, EXPERTS);
    talk(&mut habit, [1, 2], &[10, 11]);
    talk(&mut habit, [3, 4], &[20, 21]);
    let file = habit.encode();
    let mut again = Habit::new(LAYERS, EXPERTS);
    assert!(again.decode(&file));
    assert_eq!(again.encode(), file);
    read(&mut again, [1, 2]);
    assert_eq!(hottest(&mut again, 4), [10, 11]);

    for bad in [&file[..file.len() - 1], &file[1..], b"", MAGIC] {
        assert!(!again.decode(bad));
    }
    assert!(!Habit::new(LAYERS, EXPERTS + 1).decode(&file));
    assert_eq!(
        again.notes.len(),
        2,
        "file hỏng không xoá những gì đang nhớ"
    );
}

#[test]
fn old_steps_fade_and_long_runs_stay_finite() {
    let mut habit = Habit::new(LAYERS, EXPERTS);
    read(&mut habit, [1, 2]);
    habit.batch(4096, std::iter::empty());
    assert!(habit.trace().iter().all(|&n| n == 0));
    for _ in 0..5000 {
        habit.step(0, &[7]);
    }
    let trace = habit.trace();
    assert!((60..=65).contains(&trace[7]), "{}", trace[7]);
    assert!(habit.gain.is_finite() && habit.recent.iter().all(|v| v.is_finite()));
    // ID lạ không làm hỏng gì.
    habit.step(LAYERS, &[999]);
}
