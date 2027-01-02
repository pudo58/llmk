//! Model FFN thường lớn hơn card. Mỗi lớp có hai phần, attention và FFN; mỗi phần nằm sẵn trên card ("ở nhà")
//! hoặc ở RAM. Attention được ưu tiên: để nó trên card thì CPU khỏi đọc K/V, thứ lớn dần theo ngữ cảnh.
//!
//! - Viết từng token: phần ở RAM tính trên CPU, vì `resident_mat` không thấy trọng số của nó.
//! - Đọc prompt theo lô: phần ở RAM vào một trong hai ô khách (`GuestOps`) rồi chạy như ở nhà. K/V của nó cũng
//!   vào một vùng khách; bản chính luôn ở host.
//! - Bắt đầu viết: vùng tạm của lượt đọc được trả, mỗi token đưa thêm một FFN lên card tới khi gần đầy
//!   (`grow`). Trước lô đọc kế thì đúng các lớp đó lại về RAM (`shrink`).
//! - K/V dài ra mà hết VRAM: FFN ở nhà cuối cùng về RAM, hết FFN thì tới attention (`drop_part`).

use super::*;
use llmk_consts::decoder::gpu::split::GROW_SPARE;

/// Một ma trận của lớp: khoá host, chỗ trong ô khách và hình dạng.
#[derive(Clone)]
struct LayerMat {
    part: usize,
    id: llmk_core::ResidentId,
    key: HostKey,
    at: usize,
    rows: usize,
    cols: usize,
    kind: DevKind,
}

/// Các lớp của model FFN thường. Rỗng với model khác.
#[derive(Default)]
pub(super) struct Layers {
    mats: Vec<Vec<LayerMat>>,
    /// Byte của ô khách, đủ cho lớp lớn nhất.
    cell: usize,
    /// Attention, rồi FFN, của các lớp `0..home` nằm trên card.
    pub(super) home: [usize; 2],
    /// Lớp và các phần đang nằm trong từng ô, rồi vùng K/V khách của ô đó (địa chỉ, số vị trí).
    held: [Option<(usize, [bool; 2])>; 2],
    kv: [(u64, usize); 2],
    /// Ô dùng gần nhất.
    last: usize,
    /// Lớp mà lô đang chạy.
    busy: Option<usize>,
    grown: Grown,
}

/// FFN lên card thêm trong lúc viết.
#[derive(Default)]
struct Grown {
    /// Số FFN ở nhà trước khi thêm. `None`: chưa thêm từ lô đọc gần nhất.
    base: Option<usize>,
    /// Byte vùng tạm của lượt đọc đã trả để lấy chỗ.
    owed: u64,
    /// Card đã đầy: thôi tới lô đọc kế.
    full: bool,
}

impl Layers {
    /// `mats`: mọi ma trận resident của model. `home`: số lớp đầu có attention, FFN sẽ được ghim.
    pub(super) fn new(
        session: &Session,
        mats: &[MatSpec],
        layers: usize,
        home: [usize; 2],
    ) -> Result<Self, GpuError> {
        let mut all: Vec<Vec<&MatSpec>> = vec![Vec::new(); layers];
        for mat in mats {
            if let Some(layer) = llmk_core::block_layer(&mat.name) {
                let slot = all.get_mut(layer as usize);
                slot.ok_or_else(|| {
                    GpuError::msg(llmk_env::text!(
                        "{} ngoài số lớp",
                        "{} is outside the layer count",
                        mat.name
                    ))
                })?
                .push(mat);
            }
        }
        let mut out = Self {
            home,
            ..Default::default()
        };
        for specs in all {
            let owned: Vec<MatSpec> = specs.into_iter().cloned().collect();
            let mut end = 0usize;
            let mut heads: HashMap<usize, usize> = HashMap::new();
            let mut layer = Vec::with_capacity(owned.len());
            for (mat, place) in owned.iter().zip(places(&owned)) {
                let mut take = |bytes: u64| {
                    let at = end;
                    end = (end + bytes as usize).next_multiple_of(256);
                    at
                };
                let at = match place {
                    Some((head, off, all)) => {
                        *heads.entry(head).or_insert_with(|| take(all)) + off as usize
                    }
                    None => take(mat.bytes),
                };
                let id = session
                    .resident_id(&mat.name)
                    .map_err(|err| GpuError::msg(err.to_string()))?;
                let kind = match mat.form {
                    DevForm::F32 => DevKind::F32,
                    DevForm::Q4 => DevKind::Q4,
                    DevForm::Q6 => DevKind::Q6,
                    DevForm::Q8 => DevKind::Q8,
                    // Phải giải lúc chép: không vào ô khách được.
                    DevForm::F16 => {
                        return Err(GpuError::msg(llmk_env::text!(
                            "{} không chia lớp được",
                            "{} cannot be split by layer",
                            mat.name
                        )));
                    }
                };
                layer.push(LayerMat {
                    part: layer_part(&mat.name),
                    id,
                    key: HostKey::of(session.resident(id)),
                    at,
                    rows: mat.rows,
                    cols: mat.cols,
                    kind,
                });
            }
            out.cell = out.cell.max(end);
            out.mats.push(layer);
        }
        Ok(out)
    }

    /// Attention, FFN của `layer` không nằm sẵn trên card.
    fn away(&self, layer: usize) -> [bool; 2] {
        self.home
            .map(|home| layer >= home && layer < self.mats.len())
    }

    /// Số lớp attention có K/V riêng trên card trong `slots` lớp của model.
    pub(super) fn kv_slots(&self, slots: usize) -> usize {
        if self.mats.is_empty() {
            slots
        } else {
            slots.min(self.home[0])
        }
    }
}

/// Chỗ của từng lớp trên card.
pub(super) trait LayerRuntime {
    /// Trả VRAM của một phần: FFN ở nhà cuối cùng, hết FFN thì attention cuối cùng cùng K/V của nó. `false`
    /// khi không còn gì trả được: model không chia lớp, hoặc lô đang chạy chính lớp đó. Host giữ đủ K/V của mọi
    /// vị trí trước lượt này.
    fn drop_part(&mut self) -> Result<bool, GpuError>;

    /// Lấy lại VRAM giữa một lô: đẩy một expert, hết expert thì trả một phần của lớp khác lớp đang chạy. Lúc
    /// viết từng token thì chỉ đẩy expert: nơi gọi có thể đang giữ con trỏ trọng số của lớp bất kỳ.
    fn evict_lot(&mut self) -> Result<bool, GpuError>;

    /// Chừa `need` byte VRAM trống: đẩy expert, hết expert thì trả từng phần của lớp. Không đủ thì thôi.
    fn make_free(&mut self, need: u64) -> Result<(), GpuError>;

    /// Đưa các phần ở RAM của `layer` vào một ô khách, trừ khi đã chép trước. Trả ô.
    fn guest_put(&mut self, session: &Session, layer: usize) -> Result<usize, GpuError>;

    /// Xem `layer_enter`.
    fn enter(
        &mut self,
        session: &Session,
        layer: usize,
        room: (usize, usize),
    ) -> Result<(), GpuError>;

    /// Xem `layer_leave`.
    fn leave(&mut self, session: &Session, layer: usize, next: bool) -> Result<(), GpuError>;

    /// Đưa thêm FFN của một lớp lên card, giữa hai token. `false`: không còn lớp nào hay không còn chỗ.
    fn grow(&mut self, session: &Session) -> Result<bool, GpuError>;

    /// Trước một lô đọc: trả các FFN mà `grow` đã đưa lên. Trả số byte vùng tạm mà lô sẽ cấp lại.
    fn shrink(&mut self) -> Result<u64, GpuError>;

    /// VRAM của ô khách và K/V khách.
    fn guest_held(&self) -> u64;
}

impl LayerRuntime for Runtime {
    fn drop_part(&mut self) -> Result<bool, GpuError> {
        let last = |part: usize| {
            let layer = self.layers.home[part].checked_sub(1)?;
            (self.layers.busy != Some(layer)).then_some((part, layer))
        };
        let Some((part, layer)) = last(1).or_else(|| last(0)) else {
            return Ok(false);
        };
        self.dev.drain()?;
        let mats = self.layers.mats[layer].iter();
        for mat in mats.filter(|mat| mat.part == part) {
            if let Some(old) = self.resident.remove(&mat.key)
                && self.dev.mem.size_of(old.ptr) != 0
            {
                // Ma trận đầu của một khối chung giữ con trỏ của cả khối.
                self.dev.free_ptr(old.ptr);
            }
        }
        if part == 0
            && let Some(kv) = self.dev.attn_kv.get_mut(layer)
        {
            let old = std::mem::take(kv);
            self.dev.free_ptr(old.0);
        }
        self.layers.home[part] = layer;
        Ok(true)
    }

    fn evict_lot(&mut self) -> Result<bool, GpuError> {
        Ok(self.evict_vram()? || (self.layers.busy.is_some() && self.drop_part()?))
    }

    fn make_free(&mut self, need: u64) -> Result<(), GpuError> {
        while self.dev.mem_info()?.0 < need {
            if self.evict_vram()? {
                self.full = true;
                self.shrunk = true;
            } else if !self.drop_part()? {
                break;
            }
        }
        Ok(())
    }

    fn guest_put(&mut self, session: &Session, layer: usize) -> Result<usize, GpuError> {
        let away = self.layers.away(layer);
        // Đã chép trước đủ các phần cần: phần về RAM sau lúc đó thì chép lại.
        let ready = |held: &Option<(usize, [bool; 2])>| {
            held.is_some_and(|(at, has)| at == layer && has.iter().zip(away).all(|(h, a)| *h || !a))
        };
        if let Some(cell) = self.layers.held.iter().position(ready) {
            return Ok(cell);
        }
        let cell = 1 - self.layers.last;
        let mats = self.layers.mats[layer].iter().filter(|m| away[m.part]);
        let parts: Vec<_> = mats.map(|m| (session.resident(m.id), m.at)).collect();
        self.layers.held[cell] = None;
        self.dev.guest_load(cell, &parts)?;
        self.layers.held[cell] = Some((layer, away));
        self.layers.last = cell;
        Ok(cell)
    }

    fn enter(
        &mut self,
        session: &Session,
        layer: usize,
        (need, kv_dim): (usize, usize),
    ) -> Result<(), GpuError> {
        self.layers.busy = Some(layer);
        let away = self.layers.away(layer);
        if away == [false; 2] {
            return Ok(());
        }
        let bytes = self.layers.cell;
        if self.dev.guest_bytes() < 2 * bytes {
            self.layers.held = [None; 2];
            self.make_free((2 * bytes) as u64 + RESERVE)?;
            self.dev.guest_open(bytes)?;
        }
        // `make_free` có thể vừa trả thêm một phần của chính lớp này.
        let away = self.layers.away(layer);
        let cell = self.guest_put(session, layer)?;
        self.dev.guest_enter(cell)?;
        // K/V trước, ma trận sau: thiếu VRAM cho K/V thì lớp chưa được coi là ở trên card, và chạy trên CPU.
        // `leave` đưa K/V cũ về lại ô.
        if away[0] {
            if self.dev.attn_kv.len() <= layer {
                self.dev.attn_kv.resize(layer + 1, (0, 0, 0));
            }
            let (ptr, cap) = std::mem::take(&mut self.layers.kv[cell]);
            self.dev.attn_kv[layer] = (ptr, cap, 0);
            if cap < need {
                self.make_free((need.next_multiple_of(256) * kv_dim * 4) as u64 + RESERVE)?;
                // FP16: một hàng chiếm chỗ của nửa số f32.
                self.dev.attn_kv_reserve(layer, need, kv_dim / 2, false)?;
            }
        }
        let base = self.dev.guest_at(cell);
        let mats = self.layers.mats[layer].iter();
        for mat in mats.filter(|mat| away[mat.part]) {
            let on_card = Mat {
                ptr: base + mat.at as u64,
                rows: mat.rows,
                cols: mat.cols,
                kind: mat.kind,
            };
            self.resident.insert(mat.key, on_card);
        }
        Ok(())
    }

    fn leave(&mut self, session: &Session, layer: usize, next: bool) -> Result<(), GpuError> {
        self.layers.busy = None;
        let held = self.layers.held;
        if self.layers.away(layer) != [false; 2]
            && let Some(cell) = held
                .iter()
                .position(|at| at.is_some_and(|at| at.0 == layer))
        {
            let has = held[cell].map_or([false; 2], |at| at.1);
            let mats = self.layers.mats[layer].iter();
            for mat in mats.filter(|mat| has[mat.part]) {
                self.resident.remove(&mat.key);
            }
            if has[0]
                && let Some(kv) = self.dev.attn_kv.get_mut(layer)
            {
                let (ptr, cap, _) = std::mem::take(kv);
                self.layers.kv[cell] = (ptr, cap);
            }
            self.dev.guest_leave(cell)?;
        }
        if next && self.layers.away(layer + 1) != [false; 2] && self.dev.guest_bytes() > 0 {
            self.guest_put(session, layer + 1)?;
        }
        Ok(())
    }

    fn grow(&mut self, session: &Session) -> Result<bool, GpuError> {
        let [attn, layer] = self.layers.home;
        let away = attn == self.layers.mats.len() && layer < attn;
        // K/V chưa ở hết trên card thì chỗ trống dành cho nó. Đang nhường VRAM thì không lấy thêm.
        if !away || self.layers.grown.full || self.layers.busy.is_some() || self.dev.mem.share != 0
        {
            return Ok(false);
        }
        self.layers.grown.full = true;
        let mats: Vec<LayerMat> = self.layers.mats[layer]
            .iter()
            .filter(|mat| mat.part == 1)
            .cloned()
            .collect();
        let size = |mat: &LayerMat| session.resident(mat.id).len();
        let start = mats.iter().map(|mat| mat.at).min().unwrap_or(0);
        let end = mats.iter().map(|mat| mat.at + size(mat)).max().unwrap_or(0);
        let need = (end - start) as u64 + RESERVE + GROW_SPARE;
        let temps = self.dev.batch_bytes() as u64;
        if self.dev.mem_info()?.0 + temps < need {
            return Ok(false);
        }
        if temps > 0 {
            self.layers.held = [None; 2];
            self.dev.batch_free()?;
            self.layers.grown.owed += temps;
            // Driver có thể trả lại ít hơn số byte đã cấp.
            if self.dev.mem_info()?.0 < need {
                return Ok(false);
            }
        }
        let base = match self.dev.alloc(end - start) {
            Ok(ptr) => ptr,
            Err(err) if err.code == CUDA_OOM => return Ok(false),
            Err(err) => return Err(err),
        };
        for mat in &mats {
            let ptr = base + (mat.at - start) as u64;
            if let Err(err) = self.dev.upload(ptr, session.resident(mat.id)) {
                self.dev.free_ptr(base);
                return Err(err);
            }
        }
        for mat in mats {
            let on_card = Mat {
                ptr: base + (mat.at - start) as u64,
                rows: mat.rows,
                cols: mat.cols,
                kind: mat.kind,
            };
            self.resident.insert(mat.key, on_card);
        }
        self.layers.grown.base.get_or_insert(layer);
        self.layers.grown.full = false;
        self.layers.home[1] += 1;
        Ok(true)
    }

    fn shrink(&mut self) -> Result<u64, GpuError> {
        let old = std::mem::take(&mut self.layers.grown);
        while old.base.is_some_and(|base| self.layers.home[1] > base) && self.drop_part()? {}
        Ok(old.owed)
    }

    fn guest_held(&self) -> u64 {
        let kv = self.layers.kv.map(|(ptr, _)| self.dev.mem.size_of(ptr));
        (self.dev.guest_bytes() + kv.iter().sum::<usize>()) as u64
    }
}

/// Trước một token: xem `LayerRuntime::grow`.
pub(crate) fn layers_grow(session: &Session) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut().filter(|rt| !rt.layers.mats.is_empty()) else {
        return Ok(());
    };
    // Chế độ tất định đòi kết quả không phụ thuộc các lượt trước.
    if !llmk_env::DETERMINISTIC.on() {
        rt.grow(session).map_err(|err| GemvError::Device(err.msg))?;
    }
    Ok(())
}

/// Lô sắp chạy `layer`: phần ở RAM thì đưa trọng số vào ô khách, và lấy K/V khách đủ `need` vị trí. Lỗi thiếu
/// VRAM thì lớp chạy trên CPU như lúc viết.
pub(crate) fn layer_enter(
    session: &Session,
    layer: usize,
    room: (usize, usize),
) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut().filter(|rt| !rt.layers.mats.is_empty()) else {
        return Ok(());
    };
    match rt.enter(session, layer, room) {
        Err(err) if err.code != CUDA_OOM => Err(GemvError::Device(err.msg)),
        _ => Ok(()),
    }
}

/// Lệnh của `layer` đã xếp xong. `next`: chép luôn lớp kế vào ô còn lại, trong lúc card tính lớp này.
pub(crate) fn layer_leave(session: &Session, layer: usize, next: bool) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut().filter(|rt| !rt.layers.mats.is_empty()) else {
        return Ok(());
    };
    rt.leave(session, layer, next)
        .map_err(|err| GemvError::Device(err.msg))
}
