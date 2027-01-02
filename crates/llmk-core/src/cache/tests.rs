use super::*;

struct MemReader {
    data: Vec<u8>,
}

impl RandomRead for MemReader {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), CacheError> {
        let start = offset as usize;
        let end = start + dst.len();
        let src = self
            .data
            .get(start..end)
            .ok_or_else(|| CacheError::Io("vượt file".into()))?;
        dst.copy_from_slice(src);
        Ok(())
    }
}

#[test]
fn clear_idle_requires_release_and_restores_slot_order() {
    let mut cache = ExpertCache::new(reader(), 3);
    let key = ExpertKey {
        layer: 0,
        expert: 1,
    };
    let slot = cache.acquire(key, 16, 16).unwrap();
    assert!(cache.clear_idle().is_err());
    cache.release(slot).unwrap();
    cache.clear_idle().unwrap();
    assert!(!cache.contains(key));
    assert_eq!(cache.acquire(key, 16, 16).unwrap(), 0);
    assert_eq!(cache.read_count(), 2);
}

/// Expert bị hạ nhường chỗ trước expert cũ hơn nó; expert đang có người giữ thì không đổi.
#[test]
fn cooled_experts_leave_first() {
    let mut cache = ExpertCache::new(reader(), 3);
    let key = |expert| ExpertKey { layer: 0, expert };
    let slots = [1, 2, 3].map(|e| cache.acquire(key(e), e as u64 * 16, 16).unwrap());
    cache.release(slots[0]).unwrap();
    cache.release(slots[1]).unwrap();
    cache.cool(&[key(2), key(3), key(9)]);
    cache.release(slots[2]).unwrap();
    for (new, gone) in [(4, 2), (5, 1), (6, 3)] {
        let slot = cache.acquire(key(new), new as u64 * 16, 16).unwrap();
        cache.release(slot).unwrap();
        assert!(!cache.contains(key(gone)), "{gone} phải ra trước");
    }
}

#[test]
fn duplicate_misses_do_not_reserve_two_slots() {
    let mut cache = ExpertCache::new(reader(), 2);
    let key = |expert| ExpertKey { layer: 0, expert };
    assert!(cache.reserve_batch(&[key(1), key(1)], 16).is_err());
    let batch = cache.reserve_batch(&[key(1), key(2)], 16).unwrap();
    cache.abort_batch(batch);
}

#[test]
fn acquire_batch_matches_sequential_acquire() {
    let mut seq = ExpertCache::new(reader(), 3);
    let mut bat = ExpertCache::new(reader(), 3);
    let key = |expert| ExpertKey { layer: 0, expert };
    let rounds: [&[u32]; 3] = [&[1, 2], &[2, 5, 6], &[7, 1]];
    for keys in rounds {
        let keys: Vec<ExpertKey> = keys.iter().map(|&e| key(e)).collect();
        let a: Vec<usize> = keys
            .iter()
            .map(|k| seq.acquire(*k, k.expert as u64 * 16, 16).unwrap())
            .collect();
        let b = bat
            .acquire_batch(&keys, 16, |r, bufs| {
                for (k, buf) in bufs.iter_mut() {
                    buf.resize(16, 0);
                    r.read_at(k.expert as u64 * 16, buf)?;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(a, b);
        for (&sa, &sb) in a.iter().zip(&b) {
            assert_eq!(seq.bytes(sa).unwrap(), bat.bytes(sb).unwrap());
        }
        for (&sa, &sb) in a.iter().zip(&b) {
            seq.release(sa).unwrap();
            bat.release(sb).unwrap();
        }
        assert_eq!(seq.take_stats().misses, bat.take_stats().misses);
        assert_eq!(seq.idle, bat.idle);
    }
    // Không đủ slot: lỗi và không giữ gì.
    let keys: Vec<ExpertKey> = (0..4).map(key).collect();
    assert!(bat.acquire_batch(&keys, 16, |_, _| Ok(())).is_err());
    assert_eq!(bat.idle.len() + bat.free.len(), 3);
}

#[test]
fn reserve_abort_then_commit_out_of_order_reads() {
    let mut cache = ExpertCache::new(reader(), 2);
    let key = |expert| ExpertKey { layer: 0, expert };
    let batch = cache.reserve_batch(&[key(3), key(4)], 16).unwrap();
    assert_eq!(batch.miss_at, vec![0, 1]);
    cache.abort_batch(batch);
    assert_eq!(cache.free.len(), 2);
    let mut batch = cache.reserve_batch(&[key(3), key(4)], 16).unwrap();
    let mut bufs = std::mem::take(&mut batch.bufs);
    // Đọc ngược thứ tự, như luồng đọc song song.
    for (k, buf) in bufs.iter_mut().rev() {
        buf.resize(16, 0);
        cache.reader.read_at(k.expert as u64 * 16, buf).unwrap();
    }
    let slots = cache.commit_batch(batch, bufs, 16).unwrap();
    assert_eq!(cache.bytes(slots[0]).unwrap()[0], 3);
    assert_eq!(cache.bytes(slots[1]).unwrap()[0], 4);
    for slot in slots {
        cache.release(slot).unwrap();
    }
    assert_eq!(cache.idle.len(), 2);
}

fn reader() -> MemReader {
    let mut data = vec![0u8; 8 * 16];
    for expert in 0..8u8 {
        data[expert as usize * 16] = expert;
    }
    MemReader { data }
}

#[test]
fn one_slot_walks_eight_experts() {
    let mut cache = ExpertCache::new(reader(), 1);
    let mut got = Vec::new();
    for expert in 0..8u32 {
        let key = ExpertKey { layer: 3, expert };
        let slot = cache.acquire(key, expert as u64 * 16, 4).unwrap();
        got.push((expert, cache.bytes(slot).unwrap()[0]));
        cache.release(slot).unwrap();
    }
    assert_eq!(cache.read_count(), 8);
    assert_eq!(got, (0..8).map(|e| (e, e as u8)).collect::<Vec<_>>());
}

#[test]
fn second_acquire_of_the_same_key_does_not_read() {
    let mut cache = ExpertCache::new(reader(), 1);
    let key = ExpertKey {
        layer: 0,
        expert: 2,
    };
    let first = cache.acquire(key, 2 * 16, 4).unwrap();
    let second = cache.acquire(key, 2 * 16, 4).unwrap();
    assert_eq!(first, second);
    assert_eq!(cache.read_count(), 1);
    cache.release(first).unwrap();
    cache.release(second).unwrap();
    let again = cache.acquire(key, 2 * 16, 4).unwrap();
    assert_eq!(cache.read_count(), 1);
    assert_eq!(cache.bytes(again).unwrap()[0], 2);
}

#[test]
fn held_slot_is_not_evicted() {
    let mut cache = ExpertCache::new(reader(), 1);
    let held = cache
        .acquire(
            ExpertKey {
                layer: 0,
                expert: 0,
            },
            0,
            4,
        )
        .unwrap();
    let err = cache
        .acquire(
            ExpertKey {
                layer: 0,
                expert: 1,
            },
            16,
            4,
        )
        .unwrap_err();
    assert!(matches!(err, CacheError::NoFreeSlot));
    assert_eq!(cache.read_count(), 1);
    cache.release(held).unwrap();
}

#[test]
fn store_idle_stays_until_acquire_and_does_not_reread() {
    let mut cache = ExpertCache::new(reader(), 2);
    let key = ExpertKey {
        layer: 1,
        expert: 2,
    };
    assert!(cache.store_idle(key, Blob::Own(vec![7, 7, 7, 7])).unwrap());
    assert!(!cache.store_idle(key, Blob::Own(vec![1, 1, 1, 1])).unwrap());
    assert_eq!(cache.read_count(), 1);
    let slot = cache.acquire(key, 0, 4).unwrap();
    assert_eq!(cache.bytes(slot).unwrap()[0], 7);
    assert_eq!(cache.read_count(), 1);
    cache.release(slot).unwrap();
}

#[test]
fn acquire_fill_skips_disk_on_second_hit() {
    let mut cache = ExpertCache::new(reader(), 2);
    let key = ExpertKey {
        layer: 0,
        expert: 0,
    };
    let slot = cache
        .acquire_fill(key, 4, |r, dst| {
            r.read_at(0, dst)?;
            Ok(())
        })
        .unwrap();
    assert_eq!(cache.bytes(slot).unwrap()[0], 0);
    cache.release(slot).unwrap();
    let slot2 = cache
        .acquire_fill(key, 4, |_r, dst| {
            dst.fill(9);
            Ok(())
        })
        .unwrap();
    assert_eq!(cache.read_count(), 1);
    assert_eq!(cache.bytes(slot2).unwrap()[0], 0);
    cache.release(slot2).unwrap();
}

#[test]
fn released_expert_is_evicted_when_the_only_slot_is_reused() {
    let mut cache = ExpertCache::new(reader(), 1);
    let slot = cache
        .acquire(
            ExpertKey {
                layer: 0,
                expert: 0,
            },
            0,
            4,
        )
        .unwrap();
    cache.release(slot).unwrap();
    let slot = cache
        .acquire(
            ExpertKey {
                layer: 0,
                expert: 1,
            },
            16,
            4,
        )
        .unwrap();
    cache.release(slot).unwrap();
    let _slot = cache
        .acquire(
            ExpertKey {
                layer: 0,
                expert: 0,
            },
            0,
            4,
        )
        .unwrap();
    assert_eq!(cache.read_count(), 3);
}
