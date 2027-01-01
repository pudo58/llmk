use super::*;

#[test]
pub(super) fn expert_upload_excludes_catalog_padding() {
    use GemvDType::{Q4K, Q6K};
    let mut blob = vec![0u8; 2_039_808];
    blob[1_769_472..].fill(0xa5);
    for (down, len, used) in [(Q4K, 589_824, 1_769_472), (Q6K, 860_160, 2_039_808)] {
        let job = ExpertJob {
            key: ExpertKey {
                layer: 0,
                expert: 0,
            },
            blob: &blob,
            part_lens: &[589_824, 589_824, len],
            types: [Q4K, Q4K, down],
            hidden: 2048,
            intermediate: 512,
        };
        let upload = parts_of(&job).unwrap().unwrap();
        assert_eq!(upload.raw.len(), used);
        assert_eq!(upload.raw.as_ptr(), blob.as_ptr());
        for part in upload.parts {
            let block = if part.kind == 0 { 144 } else { 210 };
            let end = part.offset + part.rows * part.cols / 256 * block;
            assert!(end <= upload.raw.len());
        }
        assert_eq!(upload.parts[2].offset + len, used);
    }
}

const KV: usize = 512;

/// Runtime giữ `n` expert rỗng, mỗi expert 1 MiB trong một khối arena.
fn with_experts(n: usize) -> Option<Runtime> {
    let dev = super::super::drv::open_or_skip()?;
    let mut rt = Runtime::bare(dev, "test".into());
    let mut arena = Arena::new(1 << 20);
    arena.add_block(rt.dev.alloc(n << 20).unwrap(), n);
    for expert in 0..n as u32 {
        let (ptr, backing) = arena.take().unwrap();
        let part = Part {
            offset: 0,
            rows: 2,
            cols: 256,
            kind: 0,
        };
        let slot = Slot {
            ptr,
            bytes: 1 << 20,
            host: [HostKey::default(); 3],
            parts: [part; 3],
            last: u64::from(expert),
            users: 0,
            backing,
            sole: false,
        };
        rt.experts.insert(ExpertKey { layer: 0, expert }, slot);
    }
    rt.arena = Some(arena);
    rt.cap = n;
    Some(rt)
}

/// KV hết chỗ khi card đang giữ đủ expert: expert bị đẩy trước khi token chọn chế độ, nên token
/// chuyển sang tiếp sức thay vì trượt giữa chừng. K/V đã có giữ nguyên bit.
#[test]
fn kv_growth_evicts_before_the_token_picks_its_mode() {
    let Some(mut rt) = with_experts(4) else {
        return;
    };
    let k: Vec<f32> = (0..256 * KV).map(|i| i as f32).collect();
    let v: Vec<f32> = k.iter().map(|x| -x).collect();
    rt.dev.attn_kv_reserve(0, 256, KV, false).unwrap();
    rt.dev.attn_kv_sync(0, &k, &v, KV).unwrap();
    // Còn 1 MiB, vùng KV mới cần 2 MiB.
    rt.dev.mem.limit = rt.dev.mem.bytes + (1 << 20);
    let mode = rt.flow_mode(None, 4, (1, 256, KV)).unwrap();
    assert!(mode.moe && mode.full);
    assert_eq!(rt.experts.len(), 4, "chưa hết chỗ thì không đẩy gì");
    let mode = rt.flow_mode(None, 4, (1, 257, KV)).unwrap();
    assert!(mode.block && mode.relay && !mode.full);
    assert!(rt.experts.is_empty());
    assert!(!rt.dev.attn_kv_full(0, 257), "vị trí 257 đã có chỗ");
    let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(rt.dev.kv_bits(KV), [bits(&k), bits(&v)]);
}

/// Nấc nới K/V theo công thức chỉ dùng khi cache expert đủ lớn.
#[test]
fn the_kv_step_needs_a_large_expert_cache() {
    let Some(mut rt) = with_experts(4) else {
        return;
    };
    super::attn_full::kv_step_set(&mut rt, 10, 512);
    assert_eq!(rt.dev.kv_step, 256);
    rt.cap = 1024;
    super::attn_full::kv_step_set(&mut rt, 10, 512);
    assert_eq!(rt.dev.kv_step, 2048);
}

/// Địa chỉ RAM của expert đã thả không được dùng để tra trọng số trên card.
#[test]
fn a_released_expert_is_not_found_by_its_old_address() {
    let Some(mut rt) = with_experts(1) else {
        return;
    };
    let key = ExpertKey {
        layer: 0,
        expert: 0,
    };
    let ram = vec![0u8; 288];
    let ptr = rt.experts[&key].ptr;
    rt.dev.memset_zero(ptr, 1 << 20).unwrap();
    rt.bind_hosts(
        key,
        [HostKey::of(&ram), HostKey::default(), HostKey::default()],
    );
    let (x, mut y) = (vec![1f32; 256], [7f32; 2]);
    rt.acquire_cached(key);
    assert!(rt.launch(&ram, 2, 256, &x, &mut y).unwrap());
    assert_eq!(y, [0.0; 2]);
    rt.release_cached(key);
    assert!(!rt.launch(&ram, 2, 256, &x, &mut y).unwrap());
}

/// Lỗi giữa chừng không làm mất ô bảng expert chờ ghi.
#[test]
fn failed_route_keeps_pending_table_cells() {
    let Some(mut rt) = with_experts(1) else {
        return;
    };
    rt.etab_pending = vec![(3, [1, 2, 3, 0]), (3, [0; 4])];
    let failed = rt.with_etab_pending(0, |_, cells| {
        assert_eq!(cells, [(96, [1, 2, 3, 0]), (96, [0; 4])]);
        Err::<(), _>(GpuError::msg("lỗi"))
    });
    assert!(failed.is_err());
    assert_eq!(rt.etab_pending.len(), 2);
    let again = rt.with_etab_pending(0, |_, cells| Ok(cells.len())).unwrap();
    assert_eq!(again, 2);
    assert!(rt.etab_pending.is_empty());
}
