//! Nạp mọi expert vào RAM trên luồng nền, để lúc đó luồng chính chuẩn bị card.
//!
//! Mỗi lớp là một khối RAM liền: expert theo ID, mỗi expert là gate, up, down nối nhau. Các luồng
//! đọc chép thẳng từ file vào chỗ cuối cùng của từng phần. Hai làn đọc hai lớp cùng lúc, nên hàng
//! đợi của ổ đĩa không cạn khi một lớp sắp xong.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

use llmk_consts::engine::io::LOAD_LANES;

use super::*;
use crate::cache::{Blob, CacheError};
use crate::io::{Piece, ReadWatch, load_reads, read_pieces};

/// Phần gate, up, down của một lớp trong file, và số thứ tự nạp của lớp.
#[derive(Clone, Debug)]
pub(crate) struct LayerSource {
    pub layer: u32,
    /// (offset file của expert 0, byte mỗi expert).
    pub parts: Vec<(u64, usize)>,
}

/// Expert của một lớp đã nằm trong RAM, expert đầu ở byte `first` của `block`.
struct LayerBlock {
    layer: u32,
    block: Arc<Vec<u8>>,
    first: usize,
    len: usize,
}

type Loaded = (usize, Result<LayerBlock, CacheError>);

/// Lượt nạp đang chạy, do `begin` tạo. Bỏ nó thì các luồng dừng sớm.
pub struct ExpertLoad {
    ready: Receiver<Loaded>,
    /// Lớp đọc xong trước lượt của nó.
    early: BTreeMap<usize, LayerBlock>,
    /// Số lớp đã đưa vào cache, và tổng số lớp.
    stored: usize,
    layers: usize,
    /// Số expert đã đưa vào cache.
    experts: u64,
    bytes: u64,
    watch: Arc<ReadWatch>,
    lanes: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for ExpertLoad {
    fn drop(&mut self) {
        self.watch.stop.store(true, Ordering::Relaxed);
        for lane in self.lanes.drain(..) {
            let _ = lane.join();
        }
    }
}

impl ExpertLoad {
    /// Ở chế độ preload, bắt đầu đọc mọi expert `session` chưa có vào RAM trên luồng nền. `None` khi không
    /// còn gì để đọc. Expert vào cache qua `next`.
    pub fn begin(session: &Session) -> Result<Option<Self>, SessionError> {
        if session.plan.file.decision.mode != ExpertMode::Preload {
            return Ok(None);
        }
        let Some(catalog) = &session.catalog else {
            return Ok(None);
        };
        let experts = catalog.experts_per_layer as usize;
        let sources = catalog.load_order(|key| session.expert_cache.contains(key));
        let total = catalog
            .layer_count()
            .checked_mul(experts)
            .ok_or(CacheError::Overflow)?;
        if total > session.expert_cache.capacity() {
            return Err(CacheError::Io(format!(
                "preload {total} expert nhưng cache chỉ có {} slot",
                session.expert_cache.capacity()
            ))
            .into());
        }
        if sources.is_empty() {
            return Ok(None);
        }
        let bytes = sources
            .iter()
            .flat_map(|source| &source.parts)
            .map(|part| part.1 as u64 * experts as u64)
            .sum();
        let reads = load_reads();
        let lanes = if reads < 2 * LOAD_LANES {
            1
        } else {
            LOAD_LANES
        };
        let layers = sources.len();
        let (out, ready) = channel();
        let mut load = Self {
            ready,
            early: BTreeMap::new(),
            stored: 0,
            layers,
            experts: 0,
            bytes,
            watch: Arc::default(),
            lanes: Vec::with_capacity(lanes),
        };
        let (sources, next) = (Arc::new(sources), Arc::new(AtomicUsize::new(0)));
        for lane in 0..lanes {
            let n = reads / lanes + usize::from(lane < reads % lanes);
            let readers = session
                .expert_cache
                .reader()
                .open_bulk(n, bytes)
                .map_err(|err| CacheError::Io(err.to_string()))?;
            let lane = Lane {
                readers,
                sources: sources.clone(),
                next: next.clone(),
                watch: load.watch.clone(),
                experts,
                out: out.clone(),
            };
            let thread = std::thread::Builder::new()
                .name("llmk-nap-expert".into())
                .spawn(move || lane.run())
                .map_err(|err| CacheError::Io(err.to_string()))?;
            load.lanes.push(thread);
        }
        Ok(Some(load))
    }

    /// Số byte expert còn chưa đọc, tức phần RAM lượt nạp này sẽ còn lấy.
    pub fn left(&self) -> u64 {
        self.bytes
            .saturating_sub(self.watch.done.load(Ordering::Relaxed))
    }

    /// Số expert đã đưa vào cache.
    pub fn experts(&self) -> u64 {
        self.experts
    }

    /// Đợi lớp kế theo thứ tự trong file rồi đưa expert của nó vào cache của `session` đã tạo lượt
    /// nạp. `false` khi mọi lớp đã vào. Thứ tự LRU không phụ thuộc lớp nào đọc xong trước.
    pub fn next(&mut self, session: &mut Session) -> Result<bool, SessionError> {
        if self.stored == self.layers {
            return Ok(false);
        }
        let layer = loop {
            if let Some(layer) = self.early.remove(&self.stored) {
                break layer;
            }
            let (at, got) = self
                .ready
                .recv()
                .map_err(|_| CacheError::Io("luồng nạp expert dừng bất thường".into()))?;
            self.early.insert(at, got?);
        };
        self.stored += 1;
        let per_layer = session.catalog()?.experts_per_layer;
        let mut start = layer.first;
        for expert in 0..per_layer {
            let data = Blob::Part {
                block: layer.block.clone(),
                range: start..start + layer.len,
            };
            start += layer.len;
            let key = ExpertKey {
                layer: layer.layer,
                expert,
            };
            self.experts += u64::from(session.expert_cache.store_idle(key, data)?);
        }
        let total = self.layers as u64 * u64::from(per_layer);
        if total >= 1024 && self.experts.is_multiple_of(2048) {
            eprintln!("llmk: RAM expert {}/{total}", self.experts);
            let _ = std::io::Write::flush(&mut std::io::stderr());
        }
        Ok(true)
    }
}

/// Vùng `bytes` byte 0. Hệ điều hành chỉ cấp trang khi luồng đọc ghi vào, nên không tốn một lượt
/// xoá riêng.
fn zeroed(bytes: usize) -> Result<Vec<u8>, CacheError> {
    let no_ram = || CacheError::Io("hết RAM cho expert".into());
    let layout = std::alloc::Layout::array::<u8>(bytes).map_err(|_| no_ram())?;
    if bytes == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: `layout` khác 0 byte.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return Err(no_ram());
    }
    // SAFETY: `ptr` do bộ cấp phát toàn cục cấp với đúng layout của `Vec<u8>` sức chứa `bytes`,
    // và cả vùng đã là 0.
    Ok(unsafe { Vec::from_raw_parts(ptr, bytes, bytes) })
}

/// Đọc một lớp. Expert đầu nằm ở đầu trang để ghim được từng đoạn của khối (`LLMK_GPU_PIN_RAM`).
fn read_layer(
    readers: &mut [FileReader],
    source: &LayerSource,
    experts: usize,
    watch: &ReadWatch,
) -> Result<LayerBlock, CacheError> {
    const PAGE: usize = 4096;
    let len: usize = source.parts.iter().map(|part| part.1).sum();
    let total = len.checked_mul(experts).ok_or(CacheError::Overflow)?;
    let mut block = zeroed(total.checked_add(PAGE).ok_or(CacheError::Overflow)?)?;
    let first = block.as_ptr().align_offset(PAGE).min(PAGE);
    let mut pieces = Vec::with_capacity(experts * source.parts.len());
    for (expert, mut rest) in block[first..first + total]
        .chunks_mut(len.max(1))
        .enumerate()
    {
        for &(base, slice) in &source.parts {
            let (dst, tail) = rest.split_at_mut(slice);
            rest = tail;
            let offset = (expert as u64)
                .checked_mul(slice as u64)
                .and_then(|at| at.checked_add(base))
                .ok_or(CacheError::Overflow)?;
            pieces.push(Piece { offset, dst });
        }
    }
    read_pieces(readers, pieces, watch)?;
    Ok(LayerBlock {
        layer: source.layer,
        block: Arc::new(block),
        first,
        len,
    })
}

struct Lane {
    readers: Vec<FileReader>,
    sources: Arc<Vec<LayerSource>>,
    next: Arc<AtomicUsize>,
    watch: Arc<ReadWatch>,
    experts: usize,
    out: Sender<Loaded>,
}

impl Lane {
    fn run(mut self) {
        while !self.watch.stop.load(Ordering::Relaxed) {
            let at = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(source) = self.sources.get(at) else {
                return;
            };
            let got = read_layer(&mut self.readers, source, self.experts, &self.watch);
            let failed = got.is_err();
            if self.out.send((at, got)).is_err() || failed {
                return;
            }
        }
    }
}

impl Session {
    /// Khi planner chọn preload, đọc hết expert vào RAM trước token đầu.
    /// Lần sau không đọc đĩa. Chế độ LRU trả 0.
    pub fn preload_routed_experts(&mut self) -> Result<u64, SessionError> {
        let Some(mut load) = ExpertLoad::begin(self)? else {
            return Ok(0);
        };
        while load.next(self)? {}
        Ok(load.experts())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, OutValue, TensorOut, write_gguf};

    const LAYERS: u32 = 5;
    const EXPERTS: usize = 4;

    /// 5 lớp, 4 expert, ba phần cỡ khác nhau, `down` nằm trước `gate` trong file.
    fn model(name: &str) -> std::path::PathBuf {
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(LAYERS)),
            ("llama.expert_count".into(), OutValue::U32(EXPERTS as u32)),
            ("llama.expert_used_count".into(), OutValue::U32(1)),
        ];
        let mut tensors = Vec::new();
        for layer in 0..LAYERS as usize {
            for (part, (kind, dim)) in [("down", 300u64), ("gate", 100), ("up", 200)]
                .into_iter()
                .enumerate()
            {
                let bytes = dim as usize * 4;
                tensors.push(TensorOut {
                    name: format!("blk.{layer}.ffn_{kind}_exps.weight"),
                    dims: vec![dim],
                    ty: GgmlType::F32,
                    data: (0..bytes)
                        .map(|i| ((i * 7 + layer * 53 + part * 101) % 251) as u8)
                        .collect(),
                });
            }
        }
        let path =
            std::env::temp_dir().join(format!("llmk-nap-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, write_gguf(&meta, &tensors).unwrap()).unwrap();
        path
    }

    #[test]
    fn background_load_gives_the_same_bytes_as_reading_each_expert() {
        let path = model("byte");
        let mut session = Session::open(&path, 1 << 20, 0).unwrap();
        assert_eq!(session.plan().file.decision.mode, ExpertMode::Preload);
        let mut load = ExpertLoad::begin(&session).unwrap().unwrap();
        let mut layers = 0;
        while load.next(&mut session).unwrap() {
            layers += 1;
            assert_eq!(session.preloaded_experts().len(), layers * EXPERTS);
        }
        assert_eq!((layers, load.left()), (LAYERS as usize, 0));
        assert_eq!(load.experts(), u64::from(LAYERS) * EXPERTS as u64);
        drop(load);
        let catalog = session.catalog().unwrap().clone();
        let mut reader = FileReader::open(&path).unwrap();
        let mut want = vec![0u8; catalog.per_expert_bytes];
        for layer in 0..LAYERS {
            for expert in 0..EXPERTS as u32 {
                let key = ExpertKey { layer, expert };
                catalog.read_expert(&mut reader, key, &mut want).unwrap();
                assert_eq!(session.expert_cache().peek(key), Some(&want[..]), "{key:?}");
            }
        }
        // Mọi expert đã có: không còn gì để nạp.
        assert!(ExpertLoad::begin(&session).unwrap().is_none());
        drop((session, reader));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dropping_a_load_early_stops_its_threads() {
        let path = model("bo");
        let mut session = Session::open(&path, 1 << 20, 0).unwrap();
        let mut load = ExpertLoad::begin(&session).unwrap().unwrap();
        assert!(load.next(&mut session).unwrap());
        drop(load);
        // Lượt sau chỉ nạp phần còn thiếu.
        assert_eq!(
            session.preload_routed_experts().unwrap(),
            u64::from(LAYERS - 1) * EXPERTS as u64
        );
        drop(session);
        // Windows chỉ xoá được khi không luồng nào còn giữ file.
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_file_shrunk_after_opening_is_an_error() {
        let path = model("cut");
        let mut session = Session::open(&path, 1 << 20, 0).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 600]).unwrap();
        let mut load = ExpertLoad::begin(&session).unwrap().unwrap();
        let failed = loop {
            match load.next(&mut session) {
                Ok(true) => {}
                other => break other,
            }
        };
        assert!(failed.is_err());
        drop((load, session));
        let _ = std::fs::remove_file(&path);
    }
}
