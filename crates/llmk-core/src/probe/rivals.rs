//! VRAM mà các tiến trình trên máy đang cần, theo bộ đếm hiệu năng của Windows.
//!
//! Windows cho mọi tiến trình xin quá VRAM thật rồi đẩy bớt sang RAM, không báo cho ai. Phần bị đẩy là
//! phần đã xin (`Total Committed`) trừ phần đang nằm trên card và phần vốn để ở RAM.

#[cfg(any(windows, test))]
use std::collections::HashMap;

/// Bộ nhớ của một tiến trình trên một card, theo byte.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Held {
    pid: u32,
    dedicated: u64,
    shared: u64,
    committed: u64,
}

#[cfg(any(windows, test))]
impl Held {
    fn missing(&self) -> u64 {
        self.committed.saturating_sub(self.dedicated + self.shared)
    }
}

/// VRAM của một card nhìn từ một tiến trình, theo byte.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramDemand {
    /// Phần đang có người dùng, của mọi tiến trình.
    pub used: u64,
    /// Phần các tiến trình khác đã xin nhưng đang bị đẩy sang RAM.
    pub starved: u64,
    /// Phần của chính tiến trình này đang nằm trên card.
    pub mine: u64,
    /// Tiến trình khác thiếu nhiều nhất, 0 khi không có.
    pub who: u32,
}

impl VramDemand {
    /// VRAM còn cấp được trên card `total` byte khi `used` byte đang có người dùng. Windows giữ lại một
    /// phần không cấp cho ai.
    pub fn room(used: u64, total: u64) -> u64 {
        const HELD: u64 = 512 << 20;
        total.saturating_sub(used + HELD)
    }
}

/// Thói quen của một tiến trình khác.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, Default)]
struct Habit {
    /// Phần thiếu mà nó không cần: card còn chỗ mà nó không lấy lại.
    base: u64,
    /// Số lần đo liên tiếp như vậy.
    still: u32,
    /// Đã từng thiếu nhiều, tức là đang thật sự dùng card.
    active: bool,
}

/// `room` là VRAM còn trống thật. Ứng dụng để yên bị Windows đẩy bớt ra và không cần lấy lại, nên phần
/// thiếu chỉ tính từ mức `Habit::base`. Lần đầu phải thiếu từ `MUCH` mới tính; tiến trình đang dùng card
/// thì thiếu ít cũng tính, vì chỉ một phần nhỏ nằm ngoài card đã đủ làm nó khựng.
#[cfg(any(windows, test))]
fn tally(
    held: &[Held],
    (used, room): (u64, u64),
    me: u32,
    habits: &mut HashMap<u32, Habit>,
) -> VramDemand {
    const MUCH: u64 = 256 << 20;
    const LITTLE: u64 = 16 << 20;
    const STILL: u32 = 4;
    let mut out = VramDemand {
        used,
        ..VramDemand::default()
    };
    let mut worst = 0;
    habits.retain(|pid, _| held.iter().any(|one| one.pid == *pid));
    for one in held {
        if one.pid == me {
            // Không tính phần thiếu của chính mình: lúc ghim RAM, `committed` tăng trước `shared`.
            out.mine = one.dedicated;
            continue;
        }
        let missing = one.missing();
        let habit = habits.entry(one.pid).or_default();
        habit.base = habit.base.min(missing);
        let mut short = missing - habit.base;
        if short > 0 && room >= short {
            habit.still += 1;
            if habit.still >= STILL {
                (habit.base, habit.still, short) = (missing, 0, 0);
            }
        } else {
            habit.still = 0;
        }
        habit.active |= short >= MUCH;
        if habit.active && short >= LITTLE {
            out.starved += short;
            if short > worst {
                (worst, out.who) = (short, one.pid);
            }
        }
    }
    out
}

/// `pid_1234_luid_0x00000000_0x0000BEFE_phys_0` thành (1234, phần từ `luid`).
#[cfg(any(windows, test))]
fn instance(name: &str) -> Option<(u32, &str)> {
    let (pid, card) = name.strip_prefix("pid_")?.split_once('_')?;
    Some((pid.parse().ok()?, card))
}

#[cfg(windows)]
pub use pdh::{VramRivals, process_name};

#[cfg(windows)]
mod pdh {
    use super::{Habit, Held, VramDemand, instance, tally};
    use std::collections::HashMap;
    use std::ffi::c_void;

    type Handle = *mut c_void;

    #[repr(C)]
    struct Value {
        status: u32,
        large: i64,
    }

    #[repr(C)]
    struct Item {
        name: *const u16,
        value: Value,
    }

    /// Chỉ nhận số đo hợp lệ và tên kết thúc ngay trong vùng chuỗi PDH cấp.
    fn row(item: &Item, names: &[u16]) -> Option<(String, u64)> {
        if !matches!(item.value.status, 0 | 1) || item.name.is_null() || !item.name.is_aligned() {
            return None;
        }
        let offset = item.name.addr().checked_sub(names.as_ptr().addr())?;
        let rest = names.get(offset / 2..)?;
        let end = rest.iter().position(|&c| c == 0)?;
        (end > 0).then(|| {
            (
                String::from_utf16_lossy(&rest[..end]),
                item.value.large.max(0) as u64,
            )
        })
    }

    #[test]
    fn invalid_counter_rows_are_skipped() {
        let names = [65, 0, 66];
        let check = |name, status| {
            row(
                &Item {
                    name,
                    value: Value { status, large: 42 },
                },
                &names,
            )
        };
        let name = names.as_ptr();
        assert_eq!(check(name, 0), Some(("A".to_string(), 42)));
        assert_eq!(check(name, 1), check(name, 0));
        assert_eq!(check(name, 2), None);
        assert_eq!(check(std::ptr::null(), 0), None);
        for i in 1..=4 {
            assert_eq!(check(name.wrapping_add(i), 0), None);
        }
    }

    #[link(name = "pdh")]
    unsafe extern "system" {
        fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut Handle) -> u32;
        fn PdhAddEnglishCounterW(
            query: Handle,
            path: *const u16,
            user: usize,
            counter: *mut Handle,
        ) -> u32;
        fn PdhCollectQueryData(query: Handle) -> u32;
        fn PdhGetFormattedCounterArrayW(
            counter: Handle,
            format: u32,
            bytes: *mut u32,
            count: *mut u32,
            items: *mut Item,
        ) -> u32;
        fn PdhCloseQuery(query: Handle) -> u32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
        fn QueryFullProcessImageNameW(
            process: Handle,
            flags: u32,
            name: *mut u16,
            chars: *mut u32,
        ) -> i32;
        fn CloseHandle(handle: Handle) -> i32;
    }

    /// Các bộ đếm của một card. Tạo và dùng trên cùng một luồng.
    pub struct VramRivals {
        query: Handle,
        /// Dùng trên card, dùng trong RAM, đã xin; của từng tiến trình.
        each: [Handle; 3],
        whole: Handle,
        /// `luid_..._phys_0` của card.
        card: String,
        /// Tổng VRAM của card.
        total: u64,
        me: u32,
        habits: HashMap<u32, Habit>,
    }

    impl VramRivals {
        /// `luid` là mã card theo `cuDeviceGetLuid`, `total` là tổng VRAM. `None` khi Windows không có bộ
        /// đếm này.
        pub fn open(luid: [u8; 8], total: u64) -> Option<Self> {
            let [a, b, c, d, high @ ..] = luid;
            let (low, high) = (u32::from_le_bytes([a, b, c, d]), u32::from_le_bytes(high));
            let mut out = Self {
                query: std::ptr::null_mut(),
                each: [std::ptr::null_mut(); 3],
                whole: std::ptr::null_mut(),
                card: format!("luid_0x{high:08X}_0x{low:08X}_phys_0"),
                me: std::process::id(),
                total,
                habits: HashMap::new(),
            };
            // SAFETY: con trỏ tới trường của `out`; `Drop` đóng truy vấn.
            if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut out.query) } != 0 {
                out.query = std::ptr::null_mut();
                return None;
            }
            for (at, what) in ["Dedicated Usage", "Shared Usage", "Total Committed"]
                .iter()
                .enumerate()
            {
                out.each[at] = out.add(&format!("\\GPU Process Memory(*)\\{what}"))?;
            }
            out.whole = out.add("\\GPU Adapter Memory(*)\\Dedicated Usage")?;
            Some(out)
        }

        fn add(&self, path: &str) -> Option<Handle> {
            let path: Vec<u16> = path.encode_utf16().chain([0]).collect();
            let mut counter = std::ptr::null_mut();
            // SAFETY: `path` kết thúc bằng 0 và sống qua lời gọi; truy vấn còn mở.
            let code = unsafe { PdhAddEnglishCounterW(self.query, path.as_ptr(), 0, &mut counter) };
            (code == 0).then_some(counter)
        }

        /// Tên và giá trị của mọi thể hiện từ lần `PdhCollectQueryData` gần nhất.
        fn rows(counter: Handle) -> Option<Vec<(String, u64)>> {
            const LARGE: u32 = 0x400;
            const MORE_DATA: u32 = 0x8000_07D2;
            let (mut bytes, mut count) = (0u32, 0u32);
            // SAFETY: hỏi cỡ với buffer rỗng.
            let code = unsafe {
                PdhGetFormattedCounterArrayW(
                    counter,
                    LARGE,
                    &mut bytes,
                    &mut count,
                    std::ptr::null_mut(),
                )
            };
            if code != MORE_DATA {
                return (code == 0).then(Vec::new);
            }
            // `Item` cần căn 8 byte; chuỗi tên nằm sau các phần tử, trong cùng buffer.
            let mut room = vec![0u64; (bytes as usize).div_ceil(8)];
            let items = room.as_mut_ptr().cast::<Item>();
            // SAFETY: buffer đủ `bytes` byte và căn đúng.
            let code = unsafe {
                PdhGetFormattedCounterArrayW(counter, LARGE, &mut bytes, &mut count, items)
            };
            if code != 0 {
                return None;
            }
            let used = (count as usize).checked_mul(size_of::<Item>())?;
            if used > bytes as usize || bytes as usize > std::mem::size_of_val(&room[..]) {
                return None;
            }
            // SAFETY: hai lát không chồng nhau, căn đúng và đều nằm trong vùng đã kiểm.
            let (items, names) = unsafe {
                let names = items.add(count as usize).cast::<u16>();
                (
                    std::slice::from_raw_parts(items, count as usize),
                    std::slice::from_raw_parts(names, (bytes as usize - used) / 2),
                )
            };
            Some(items.iter().filter_map(|item| row(item, names)).collect())
        }

        pub fn read(&mut self) -> Option<VramDemand> {
            // SAFETY: truy vấn còn mở.
            if unsafe { PdhCollectQueryData(self.query) } != 0 {
                return None;
            }
            let mut held: HashMap<u32, Held> = HashMap::new();
            for (kind, &counter) in self.each.iter().enumerate() {
                for (name, bytes) in Self::rows(counter)? {
                    let Some((pid, card)) = instance(&name) else {
                        continue;
                    };
                    if !card.eq_ignore_ascii_case(&self.card) {
                        continue;
                    }
                    let one = held.entry(pid).or_insert(Held {
                        pid,
                        ..Held::default()
                    });
                    *[&mut one.dedicated, &mut one.shared, &mut one.committed][kind] += bytes;
                }
            }
            let whole = Self::rows(self.whole)?;
            let used = whole
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(&self.card))?
                .1;
            let held: Vec<Held> = held.into_values().collect();
            let room = VramDemand::room(used, self.total);
            Some(tally(&held, (used, room), self.me, &mut self.habits))
        }
    }

    impl Drop for VramRivals {
        fn drop(&mut self) {
            if !self.query.is_null() {
                // SAFETY: do `open` mở, đóng một lần.
                unsafe { PdhCloseQuery(self.query) };
            }
        }
    }

    /// Tên file chạy của tiến trình, như `chrome.exe`.
    pub fn process_name(pid: u32) -> Option<String> {
        const QUERY_LIMITED: u32 = 0x1000;
        let mut name = [0u16; 512];
        let mut chars = name.len() as u32;
        // SAFETY: handle đóng ngay sau khi hỏi; `chars` là cỡ của `name`.
        let ok = unsafe {
            let process = OpenProcess(QUERY_LIMITED, 0, pid);
            if process.is_null() {
                return None;
            }
            let ok = QueryFullProcessImageNameW(process, 0, name.as_mut_ptr(), &mut chars);
            CloseHandle(process);
            ok
        };
        let path = String::from_utf16_lossy(name.get(..chars as usize)?);
        (ok != 0).then(|| path.rsplit('\\').next().unwrap_or(&path).to_string())
    }
}

/// Hệ khác không cho xin quá VRAM thật nên không có gì để đọc.
#[cfg(not(windows))]
pub struct VramRivals;

#[cfg(not(windows))]
impl VramRivals {
    pub fn open(_luid: [u8; 8], _total: u64) -> Option<Self> {
        None
    }

    pub fn read(&mut self) -> Option<VramDemand> {
        None
    }
}

#[cfg(not(windows))]
pub fn process_name(_pid: u32) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tally_counts_only_real_shortages() {
        let mib = |m: u64| m << 20;
        let one = |pid, dedicated, shared, committed| Held {
            pid,
            dedicated: mib(dedicated),
            shared: mib(shared),
            committed: mib(committed),
        };
        // Số đo thật: A giữ 6,4 GB, B xin 3 GB mà chỉ được 850 MB; hai ứng dụng nền thiếu ít.
        let held = [
            one(7, 6482, 74, 6556),
            one(9, 850, 74, 3228),
            one(11, 27, 0, 202),
            one(12, 3209, 0, 711),
        ];
        let full = (mib(7719), 0);
        let mut habits = HashMap::new();
        let got = tally(&held, full, 7, &mut habits);
        assert_eq!((got.used, got.mine), (mib(7719), mib(6482)));
        assert_eq!((got.starved, got.who), (mib(2304), 9));
        // Nhìn từ B thì không ai khác thiếu.
        let got = tally(&held, full, 9, &mut HashMap::new());
        assert_eq!((got.starved, got.mine, got.who), (0, mib(850), 0));
        // B gần đủ rồi: vẫn tính vì đang dùng card. Ứng dụng nền thiếu hơn thế thì không.
        let mut held = held;
        held[1] = one(9, 3050, 74, 3228);
        let got = tally(&held, full, 7, &mut habits);
        assert_eq!((got.starved, got.who), (mib(104), 9));
        assert_eq!(tally(&held, full, 7, &mut HashMap::new()).starved, 0);
        // Tiến trình đã tắt thì quên.
        tally(&held[..1], full, 7, &mut habits);
        assert!(habits.is_empty());
    }

    #[test]
    fn an_app_that_leaves_room_unused_is_not_starved() {
        let mib = |m: u64| m << 20;
        let app = |missing| Held {
            pid: 5,
            committed: mib(missing),
            ..Held::default()
        };
        let mut habits = HashMap::new();
        let mut see =
            |missing, room| tally(&[app(missing)], (0, mib(room)), 7, &mut habits).starved >> 20;
        // Card đầy thì tính là thiếu. Được nhường chỗ mà bốn lần đo vẫn không lấy thì thôi tính.
        assert_eq!(see(300, 0), 300);
        assert_eq!([see(300, 400), see(300, 400), see(300, 400)], [300; 3]);
        assert_eq!([see(300, 400), see(300, 0)], [0, 0]);
        // Xin thêm thì chỉ tính phần thêm; lấy lại rồi mới thiếu thì tính từ đầu.
        assert_eq!(see(900, 0), 600);
        assert_eq!([see(0, 0), see(300, 0)], [0, 300]);
    }

    #[test]
    fn instance_names_split_into_process_and_card() {
        let card = "luid_0x00000000_0x0000BEFE_phys_0";
        assert_eq!(instance(&format!("pid_9380_{card}")), Some((9380, card)));
        assert_eq!(instance(card), None);
    }

    #[cfg(windows)]
    #[test]
    fn the_own_process_has_a_name() {
        let name = process_name(std::process::id()).unwrap();
        assert!(name.to_ascii_lowercase().ends_with(".exe"), "{name}");
    }
}
