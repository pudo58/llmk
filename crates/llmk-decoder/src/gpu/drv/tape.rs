//! Băng ghi lệnh: mọi kernel của một đoạn token chạy trong một lần giao việc cho driver.
//!
//! Trên Windows mỗi lần khởi động một kernel tốn khoảng 6–7 µs của card dù kernel gần như không
//! làm gì; trong CUDA Graph là khoảng 1 µs. Khi băng đang chạy, `enqueue` và `dtod` chỉ ghi lệnh
//! (kernel, lưới, mọi byte tham số). Lệnh nào khác động tới stream đều gọi `tape_flush` trước: đoạn
//! trùng từng byte với đoạn đã gặp thì phát lại bằng graph, đoạn lạ thì chạy từng lệnh. Nhờ so
//! khớp cả đoạn, graph không bao giờ dùng địa chỉ hay tham số cũ.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;

use super::graph::GraphApi;
use super::ops::FlowOps;
use super::{Cell, Device, GpuError};
use llmk_consts::decoder::gpu::drv::graph::{GRAPH_CAP, GRAPH_FRESH, GRAPH_OPS, TAPE_MIN};

/// Một lệnh. `func = 0` là chép giữa hai vùng device: tham số là đích, nguồn, số byte.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Op {
    func: usize,
    grid: [u32; 3],
    block: u32,
    /// Tham số đầu trong `Track::args` và số tham số.
    from: usize,
    len: usize,
}

#[derive(Default, PartialEq, Eq)]
pub(crate) struct Track {
    ops: Vec<Op>,
    /// Mỗi tham số một ô, phần trên của tham số 4 byte bằng 0.
    args: Vec<u64>,
}

impl Track {
    fn hash(&self) -> u64 {
        let mix = |h: u64, v: u64| (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
        let ops = self.ops.iter().fold(self.args.len() as u64, |h, op| {
            let grid = u64::from(op.grid[0]) << 32 | u64::from(op.grid[1]);
            let rest = u64::from(op.grid[2]) << 32 | u64::from(op.block);
            [op.func as u64, grid, rest, op.len as u64]
                .into_iter()
                .fold(h, mix)
        });
        self.args.iter().copied().fold(ops, mix)
    }
}

enum Seen {
    Once,
    /// `used`: lần giao băng gần nhất đã phát graph này.
    Graph {
        exec: usize,
        track: Track,
        used: Cell<u64>,
    },
}

/// Hash các graph phải huỷ để thêm một graph `ops` lệnh mà tổng số lệnh đang giữ không quá `most`: graph lâu
/// chưa phát nhất đi trước. `live` là (hash, lần phát gần nhất, số lệnh) của từng graph, `tick` là lần giao
/// băng hiện tại. `None`: muốn đủ chỗ thì phải huỷ graph vừa phát trong `GRAPH_FRESH` lần giao gần đây, tức
/// là graph đang dùng; khi đó đừng dựng graph mới.
fn stale(live: &[(u64, u64, usize)], ops: usize, most: usize, tick: u64) -> Option<Vec<u64>> {
    let mut held: usize = live.iter().map(|graph| graph.2).sum();
    let mut order: Vec<&(u64, u64, usize)> = live.iter().collect();
    order.sort_unstable_by_key(|graph| (graph.1, graph.0));
    let mut gone = Vec::new();
    for &&(hash, used, size) in &order {
        if held + ops <= most {
            break;
        }
        if used + GRAPH_FRESH > tick {
            return None;
        }
        held -= size;
        gone.push(hash);
    }
    (held + ops <= most).then_some(gone)
}

#[derive(Default)]
pub(super) struct Tape {
    on: Cell<bool>,
    track: RefCell<Track>,
    seen: RefCell<HashMap<u64, Seen>>,
    /// Cỡ byte từng tham số của mỗi kernel, theo handle.
    sizes: HashMap<usize, Vec<u8>>,
    launches: Cell<u64>,
    /// Driver không ghi được graph: từ đó chỉ chạy từng lệnh.
    broken: Cell<bool>,
    /// Số lần đã giao băng.
    tick: Cell<u64>,
}

impl Tape {
    /// `sizes`: xem `param_sizes`.
    pub(super) fn new(sizes: HashMap<usize, Vec<u8>>) -> Self {
        Self {
            sizes,
            ..Self::default()
        }
    }
}

/// Cỡ byte từng tham số của kernel `name` trong mã PTX.
pub(super) fn param_sizes(ptx: &str, name: &str) -> Option<Vec<u8>> {
    let at = ptx.match_indices(name).find_map(|(at, _)| {
        let head = ptx[..at].trim_end();
        let tail = ptx[at + name.len()..].trim_start();
        (head.ends_with(".entry") && tail.starts_with('(')).then_some(at)
    })?;
    let (_, rest) = ptx[at..].split_once('(')?;
    let (params, _) = rest.split_once(')')?;
    params
        .split(',')
        .map(|p| match p.split_whitespace().nth(1)? {
            ".u64" | ".b64" | ".s64" | ".f64" => Some(8),
            ".u32" | ".b32" | ".s32" | ".f32" => Some(4),
            _ => None,
        })
        .collect()
}

/// Băng ghi của `Device`.
pub(crate) trait TapeOps {
    /// Bắt đầu hoặc thôi ghi. Thôi ghi thì giao nốt phần đang có.
    fn tape_run(&self, on: bool) -> Result<(), GpuError>;

    fn tape_on(&self) -> bool;

    /// Ghi một kernel. `false`: băng tắt hoặc không biết cỡ tham số, caller tự chạy.
    fn tape_kernel(&self, func: usize, grid: [u32; 3], block: u32, args: &[*mut c_void]) -> bool;

    /// Ghi một lệnh chép giữa hai vùng device. `false`: băng tắt.
    fn tape_copy(&self, dst: u64, src: u64, bytes: usize) -> bool;

    /// Giao mọi lệnh đã ghi cho card. Gọi trước bất kỳ lệnh nào khác trên stream tính.
    fn tape_flush(&self) -> Result<(), GpuError>;

    fn tape_launch(&self, api: &GraphApi, exec: usize) -> Result<(), GpuError>;

    /// Chạy lần lượt từng lệnh.
    fn tape_play(&self, track: &Track) -> Result<(), GpuError>;

    /// Dựng graph từ các lệnh, chưa chạy lệnh nào. `None`: driver không ghi được.
    fn tape_record(&self, api: &GraphApi, track: &Track) -> Result<Option<usize>, GpuError>;

    fn tape_free(&self);

    /// `(số graph đang giữ, số lần chạy)`.
    fn tape_stats(&self) -> (usize, u64);
}

impl TapeOps for Device {
    fn tape_run(&self, on: bool) -> Result<(), GpuError> {
        if !on {
            self.tape_flush()?;
        }
        self.tape.on.set(
            on && super::tape_allowed()
                && !self.tape.broken.get()
                && self.api.graph.is_some()
                && self.kprof.is_none(),
        );
        Ok(())
    }

    fn tape_on(&self) -> bool {
        self.tape.on.get()
    }

    fn tape_kernel(&self, func: usize, grid: [u32; 3], block: u32, args: &[*mut c_void]) -> bool {
        if !self.tape.on.get() {
            return false;
        }
        let Some(sizes) = self.tape.sizes.get(&func).filter(|s| s.len() == args.len()) else {
            return false;
        };
        let track = &mut *self.tape.track.borrow_mut();
        let from = track.args.len();
        for (&arg, &size) in args.iter().zip(sizes) {
            // SAFETY: caller truyền con trỏ tới biến đúng kiểu mà kernel khai báo, còn sống.
            track.args.push(unsafe {
                match size {
                    8 => arg.cast::<u64>().read_unaligned(),
                    _ => u64::from(arg.cast::<u32>().read_unaligned()),
                }
            });
        }
        track.ops.push(Op {
            func,
            grid,
            block,
            from,
            len: args.len(),
        });
        true
    }

    fn tape_copy(&self, dst: u64, src: u64, bytes: usize) -> bool {
        if !self.tape.on.get() {
            return false;
        }
        let track = &mut *self.tape.track.borrow_mut();
        track.ops.push(Op {
            func: 0,
            grid: [0; 3],
            block: 0,
            from: track.args.len(),
            len: 3,
        });
        track.args.extend([dst, src, bytes as u64]);
        true
    }

    fn tape_flush(&self) -> Result<(), GpuError> {
        let track = std::mem::take(&mut *self.tape.track.borrow_mut());
        if track.ops.is_empty() {
            return Ok(());
        }
        let Some(api) = self.api.graph.filter(|_| track.ops.len() >= TAPE_MIN) else {
            return self.tape_play(&track);
        };
        let hash = track.hash();
        let tick = self.tape.tick.get() + 1;
        self.tape.tick.set(tick);
        let mut seen = self.tape.seen.borrow_mut();
        match seen.get(&hash) {
            Some(Seen::Graph {
                exec,
                track: old,
                used,
            }) if *old == track => {
                used.set(tick);
                self.tape_launch(&api, *exec)
            }
            // Trùng hash nhưng khác lệnh: chạy từng lệnh, giữ graph cũ.
            Some(Seen::Graph { .. }) => self.tape_play(&track),
            // Gặp lần hai mới dựng graph, để đoạn chỉ chạy một lần không tốn công dựng.
            Some(Seen::Once) => {
                let ops = track.ops.len();
                if !tape_room(&api, &mut seen, ops, tick) {
                    return self.tape_play(&track);
                }
                match self.tape_record(&api, &track)? {
                    Some(exec) => {
                        let used = Cell::new(tick);
                        seen.insert(hash, Seen::Graph { exec, track, used });
                        self.tape_launch(&api, exec)
                    }
                    None => self.tape_play(&track),
                }
            }
            None => {
                if seen.len() >= GRAPH_CAP {
                    tape_drop(&api, &mut seen);
                }
                seen.insert(hash, Seen::Once);
                self.tape_play(&track)
            }
        }
    }

    fn tape_launch(&self, api: &GraphApi, exec: usize) -> Result<(), GpuError> {
        self.tape.launches.set(self.tape.launches.get() + 1);
        // SAFETY: graph và stream thuộc context này; mọi địa chỉ trong graph trùng với lệnh vừa ghi
        // nên còn sống.
        self.check(unsafe { (api.launch)(exec as *mut c_void, self.stream as *mut c_void) })?;
        self.stream_kick()
    }

    fn tape_play(&self, track: &Track) -> Result<(), GpuError> {
        let mut args = track.args.clone();
        for op in &track.ops {
            let args = &mut args[op.from..op.from + op.len];
            if let ([dst, src, bytes], 0) = (&*args, op.func) {
                // SAFETY: như `dtod`: caller đưa hai vùng device đủ dài.
                self.check(unsafe {
                    (self.api.dtod_async)(*dst, *src, *bytes as usize, self.stream as *mut c_void)
                })?;
                continue;
            }
            // Ô u64 trên máy little-endian đọc được như tham số 4 byte.
            let mut ptrs: Vec<*mut c_void> = args
                .iter_mut()
                .map(|a| std::ptr::from_mut(a).cast())
                .collect();
            self.launch_now(op.func, op.grid, op.block, &mut ptrs)?;
        }
        Ok(())
    }

    fn tape_record(&self, api: &GraphApi, track: &Track) -> Result<Option<usize>, GpuError> {
        let stream = self.stream as *mut c_void;
        let give_up = || {
            self.tape.broken.set(true);
            self.tape.on.set(false);
            Ok(None)
        };
        // SAFETY: context current, stream riêng của device; chỉ kernel và chép device được ghi.
        if unsafe { (api.begin)(stream, 2) } != 0 {
            return give_up();
        }
        let played = self.tape_play(track);
        let mut graph = std::ptr::null_mut();
        // SAFETY: luôn đóng lượt ghi, kể cả khi một lệnh lỗi.
        let end = unsafe { (api.end)(stream, &mut graph) };
        if end != 0 || graph.is_null() {
            return give_up();
        }
        let mut exec = std::ptr::null_mut();
        // SAFETY: graph vừa ghi; bản chạy được giữ bản sao riêng.
        let code = unsafe {
            let code = (api.instantiate)(&mut exec, graph, 0);
            (api.destroy)(graph);
            code
        };
        if code != 0 || exec.is_null() || played.is_err() {
            return give_up();
        }
        Ok(Some(exec as usize))
    }

    fn tape_free(&self) {
        if let Some(api) = self.api.graph {
            tape_drop(&api, &mut self.tape.seen.borrow_mut());
        }
    }

    fn tape_stats(&self) -> (usize, u64) {
        let seen = self.tape.seen.borrow();
        let graphs = seen.values().filter(|s| matches!(s, Seen::Graph { .. }));
        (graphs.count(), self.tape.launches.get())
    }
}

/// Huỷ graph cũ để dựng được một graph `ops` lệnh (`stale`). `false`: không dựng.
fn tape_room(api: &GraphApi, seen: &mut HashMap<u64, Seen>, ops: usize, tick: u64) -> bool {
    let live: Vec<(u64, u64, usize)> = (seen.iter())
        .filter_map(|(hash, entry)| match entry {
            Seen::Graph { track, used, .. } => Some((*hash, used.get(), track.ops.len())),
            Seen::Once => None,
        })
        .collect();
    let Some(gone) = stale(&live, ops, GRAPH_OPS, tick) else {
        return false;
    };
    for hash in gone {
        if let Some(Seen::Graph { exec, .. }) = seen.remove(&hash) {
            // SAFETY: handle chỉ nằm ở đây; driver giữ tài nguyên tới khi lần chạy cuối xong.
            unsafe { (api.free_exec)(exec as *mut c_void) };
        }
    }
    true
}

fn tape_drop(api: &GraphApi, seen: &mut HashMap<u64, Seen>) {
    for (_, entry) in seen.drain() {
        if let Seen::Graph { exec, .. } = entry {
            // SAFETY: handle chỉ nằm ở đây; driver giữ tài nguyên tới khi lần chạy cuối xong.
            unsafe { (api.free_exec)(exec as *mut c_void) };
        }
    }
}

#[test]
fn stale_graphs_go_first_and_fresh_ones_stay() {
    // (hash, lần phát gần nhất, số lệnh), đang ở lần giao 1.000.
    let live = [(1, 10, 400), (2, 990, 300), (3, 500, 200), (4, 20, 100)];
    // Đủ chỗ thì không huỷ gì.
    assert_eq!(stale(&live, 24, 1024, 1000), Some(vec![]));
    // Thiếu thì huỷ từ graph lâu chưa phát nhất, chỉ tới khi đủ.
    assert_eq!(stale(&live, 100, 1024, 1000), Some(vec![1]));
    assert_eq!(stale(&live, 500, 1024, 1000), Some(vec![1, 4]));
    assert_eq!(stale(&live, 700, 1024, 1000), Some(vec![1, 4, 3]));
    // Phải đụng tới graph vừa phát, hoặc graph mới lớn hơn cả trần: không dựng.
    assert_eq!(stale(&live, 800, 1024, 1000), None);
    assert_eq!(stale(&live, 2000, 1024, 1000), None);
    assert_eq!(stale(&[], 2000, 1024, 1000), None);
    assert_eq!(stale(&[], 1024, 1024, 0), Some(vec![]));
}

#[test]
fn param_sizes_follow_the_ptx_signature() {
    let ptx = "call foo (x)\n.visible .entry foo_b(.param .u32 a)\n{ }\n.visible .entry foo(\n    .param .u64 a, .param .u32 b,\n    .param .f32 c\n)\n{ ret; }";
    assert_eq!(param_sizes(ptx, "foo"), Some(vec![8, 4, 4]));
    assert_eq!(param_sizes(ptx, "foo_b"), Some(vec![4]));
    assert_eq!(param_sizes(ptx, "bar"), None);
}
