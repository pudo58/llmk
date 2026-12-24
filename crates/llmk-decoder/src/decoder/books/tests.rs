use super::*;

const GIB: u64 = 1 << 30;

fn day(n: u64) -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(n * 86_400)
}

#[test]
fn the_oldest_documents_make_room() {
    let books = [(day(3), 4 * GIB), (day(1), 4 * GIB), (day(2), 2 * GIB)];
    // Đủ chỗ thì không bỏ gì.
    assert_eq!(room(&books, 4 * GIB, 100 * GIB), Some(vec![]));
    // Quá tổng cho phép: bỏ cũ nhất trước, chỉ tới khi đủ.
    assert_eq!(room(&books, MOST - 7 * GIB, 100 * GIB), Some(vec![1]));
    // Ổ đĩa phải còn `SPARE` sau khi ghi.
    assert_eq!(room(&books, 4 * GIB, SPARE + 3 * GIB), Some(vec![1]));
    assert_eq!(room(&books, 4 * GIB, SPARE), Some(vec![1]));
    assert_eq!(room(&books, 5 * GIB, SPARE), Some(vec![1, 2]));
    assert_eq!(room(&books, 4 * GIB, GIB), Some(vec![1, 2, 0]));
    assert_eq!(room(&[], 4 * GIB, 6 * GIB), None);
}

#[test]
fn a_head_survives_the_trip_and_damage_is_seen() {
    let head = Head {
        model: 7,
        small: 123_456,
        small_bytes: 789,
        small_sum: 42,
        marks: vec![(100, 5), (200, 6)],
    };
    let bytes = head.write();
    assert_eq!(bytes.len(), HEAD);
    assert_eq!(Head::read(&bytes), Some(head));
    for at in [0, 9, 60, HEAD - 1] {
        let mut bad = bytes.clone();
        bad[at] ^= 1;
        assert_eq!(Head::read(&bad), None, "{at}");
    }
    assert_eq!(Head::read(&bytes[..100]), None);
}

#[test]
fn digests_see_every_byte() {
    let bytes: Vec<u8> = (0..100u8).collect();
    let sum = digest(&bytes);
    for at in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[at] ^= 0x80;
        assert_ne!(digest(&bad), sum, "{at}");
    }
    assert_ne!(digest(&bytes[..99]), sum);
}

#[test]
fn a_prompt_finds_the_document_it_starts_with() {
    let doc: Vec<u32> = (0..50).collect();
    let book = |tokens: &[u32], at: &[usize]| Book {
        path: PathBuf::new(),
        bytes: 1,
        used: day(1),
        marks: trails(tokens, at.iter().copied()),
    };
    let other: Vec<u32> = (0..30).chain(90..120).collect();
    let books = Books {
        dir: PathBuf::new(),
        model: 0,
        found: vec![book(&other, &[20, 60]), book(&doc, &[40, 50])],
        writing: None,
        limits: (0, 0),
        told: false,
    };
    // Trọn tài liệu, một phần, chỉ phần chung với tài liệu kia, và không có gì.
    assert_eq!(books.find(&doc), Some((1, 1, 50)));
    assert_eq!(books.find(&doc[..45]), Some((1, 0, 40)));
    assert_eq!(books.find(&doc[..25]), Some((0, 0, 20)));
    assert_eq!(books.find(&doc[..10]), None);
    assert_eq!(
        books.find(&[doc.as_slice(), &[7]].concat()),
        Some((1, 1, 50))
    );
    // Khác một token ở đầu thì không dùng được.
    let mut moved = doc.clone();
    moved[0] = 9;
    assert_eq!(books.find(&moved), None);
}

#[test]
fn only_abandoned_parts_are_removed() {
    let dir = std::env::temp_dir().join(format!("llmk-parts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Số tiến trình không thể có, và chính tiến trình này.
    let dead = dir.join(format!("00aa-{}.llmk-part", u32::MAX - 1));
    let mine = dir.join(format!("00bb-{}.llmk-part", std::process::id()));
    let other = dir.join("ghi chú của tôi.txt");
    for path in [&dead, &mine, &other] {
        std::fs::write(path, b"x").unwrap();
    }
    let model = dir.join("model");
    std::fs::write(&model, b"m").unwrap();
    let books = Books::open(&dir, &model).unwrap();
    assert!(books.found.is_empty());
    assert!(!dead.exists() && mine.exists() && other.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
