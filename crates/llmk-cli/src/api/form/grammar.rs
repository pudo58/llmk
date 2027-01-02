//! Văn phạm trên byte: những byte nào được đứng kế trong câu trả lời.
//!
//! Văn phạm là một đồ thị nút. Trạng thái là một tập ngăn xếp, vì có lúc chưa biết đang đi nhánh nào
//! (`anyOf` hai object cùng tên trường). Đỉnh mỗi ngăn xếp luôn là nút đang đợi byte; ngăn xếp rỗng là đã xong.

use llmk_consts::cli::form::{EXPANSION_MAX, FIELDS_MAX, STACK_MAX, STACKS_MAX, chars};

pub(super) type Id = u32;

#[derive(Clone, Debug)]
pub(super) enum Node {
    Text(Vec<u8>),
    /// Một byte thuộc tập.
    Class([u64; 4]),
    /// Mọi byte tới hết chuỗi kết này.
    Until(Vec<u8>),
    /// Phần sau dấu mở ngoặc kép của chuỗi JSON, gồm cả dấu đóng. Đếm theo ký tự.
    Chars {
        min: u64,
        max: u64,
    },
    Seq(Vec<Id>),
    Alt(Vec<Id>),
    /// `body` không được khớp chuỗi rỗng.
    Repeat {
        body: Id,
        sep: Id,
        min: u64,
        max: u64,
    },
    Fields(Fields),
}

/// Các trường của một object, mỗi trường nhiều nhất một lần.
#[derive(Clone, Debug, Default)]
pub(super) struct Fields {
    /// Trường, và có bắt buộc không.
    pub items: Vec<(Id, bool)>,
    /// Trường không khai báo trước, lặp được.
    pub extra: Option<Id>,
    pub sep: Id,
    /// Phải theo thứ tự khai báo. Không thì model tự chọn thứ tự.
    pub ordered: bool,
}

impl Fields {
    /// Các lựa chọn sau khi đã viết `used` và vừa viết trường `at - 1`. `items.len()` là trường ngoài khai báo.
    fn open(&self, used: u128, at: usize) -> Vec<usize> {
        let extra = self.extra.map(|_| self.items.len());
        let free = |i: &usize| used >> i & 1 == 0;
        if !self.ordered {
            return (0..self.items.len()).filter(free).chain(extra).collect();
        }
        let mut open = Vec::new();
        for i in at.min(self.items.len())..self.items.len() {
            open.push(i);
            if self.items[i].1 {
                return open;
            }
        }
        open.extend(extra);
        open
    }

    fn enough(&self, used: u128) -> bool {
        let mut items = self.items.iter().enumerate();
        items.all(|(i, item)| !item.1 || used >> i & 1 == 1)
    }

    fn body(&self, i: usize) -> Id {
        self.items
            .get(i)
            .map_or_else(|| self.extra.expect("có trường ngoài"), |item| item.0)
    }
}

/// `at` và `count` tuỳ nút: vị trí trong `Text`, số lần đã lặp, tập trường đã viết...
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Frame {
    node: Id,
    at: u32,
    count: u128,
    /// Đang ở phần ngăn giữa hai lần lặp hay hai trường.
    gap: bool,
}

type Stack = Vec<Frame>;

/// Tính cả nhánh không sinh ngăn xếp và chi phí sao chép khung. Vượt mức thì bỏ cả bước.
#[derive(Default)]
struct Expansion {
    stacks: Vec<Stack>,
    work: usize,
}

impl Expansion {
    fn visit(&mut self, stack: &Stack) -> Option<()> {
        self.work += 1 + stack.len();
        (self.work <= EXPANSION_MAX).then_some(())
    }

    fn push(&mut self, stack: Stack) -> Option<()> {
        if self.stacks.len() >= STACKS_MAX {
            return None;
        }
        self.stacks.push(stack);
        Some(())
    }
}

#[derive(Debug, Default)]
pub(super) struct Grammar {
    nodes: Vec<Node>,
}

/// Các trạng thái có thể đang đứng. Rỗng là câu trả lời đã sai khuôn.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct State(Vec<Stack>);

impl State {
    pub fn alive(&self) -> bool {
        !self.0.is_empty()
    }

    /// Dừng ở đây thì câu trả lời trọn vẹn.
    pub fn complete(&self) -> bool {
        self.0.iter().any(Vec::is_empty)
    }

    /// Đã trọn vẹn và không viết thêm được gì.
    pub fn closed(&self) -> bool {
        self.alive() && self.0.iter().all(Vec::is_empty)
    }
}

/// Bước kế trong chuỗi JSON. `None`: byte không hợp lệ. `true`: vừa trọn một ký tự.
fn in_string(at: u32, byte: u8) -> Option<(u32, bool)> {
    use chars::*;
    let tail = |low: u8, high: u8, next: u32| (low..=high).contains(&byte).then_some((next, false));
    match at {
        PLAIN => match byte {
            b'\\' => Some((ESCAPE, false)),
            b'"' | 0..=0x1f => None,
            0x20..=0x7f => Some((PLAIN, true)),
            0xc2..=0xdf => Some((MORE + 1, false)),
            0xe0 => Some((E0, false)),
            0xed => Some((ED, false)),
            0xe1..=0xef => Some((MORE + 2, false)),
            0xf0 => Some((F0, false)),
            0xf1..=0xf3 => Some((MORE + 3, false)),
            0xf4 => Some((F4, false)),
            _ => None,
        },
        ESCAPE => match byte {
            b'u' => Some((HEX + 4, false)),
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Some((PLAIN, true)),
            _ => None,
        },
        E0 => tail(0xa0, 0xbf, MORE + 1),
        ED => tail(0x80, 0x9f, MORE + 1),
        F0 => tail(0x90, 0xbf, MORE + 2),
        F4 => tail(0x80, 0x8f, MORE + 2),
        _ if at > MORE => {
            let left = at - 1;
            let next = if left == MORE { PLAIN } else { left };
            tail(0x80, 0xbf, next).map(|(next, _)| (next, next == PLAIN))
        }
        _ => {
            let left = at - 1;
            let next = if left == HEX { PLAIN } else { left };
            byte.is_ascii_hexdigit().then_some((next, next == PLAIN))
        }
    }
}

impl Grammar {
    pub fn add(&mut self, node: Node) -> Id {
        self.nodes.push(node);
        self.nodes.len() as Id - 1
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn text(&mut self, text: &str) -> Id {
        self.add(Node::Text(text.as_bytes().to_vec()))
    }

    pub fn class(&mut self, bytes: &[u8]) -> Id {
        let mut set = [0; 4];
        for &b in bytes {
            set[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        self.add(Node::Class(set))
    }

    /// Chỗ cho một nút sẽ điền sau, để schema trỏ về chính nó được.
    pub fn later(&mut self) -> Id {
        self.add(Node::Alt(Vec::new()))
    }

    pub fn fill(&mut self, id: Id, with: Id) {
        self.nodes[id as usize] = Node::Alt(vec![with]);
    }

    pub fn start(&self, root: Id) -> State {
        let mut out = Expansion::default();
        if self.enter(root, Vec::new(), 0, &mut out).is_none() {
            return State::default();
        }
        State(out.stacks)
    }

    /// Vào nút `id` với `stack` là phần còn lại phải viết sau nó. `depth` chặn schema tự trỏ mà không viết gì.
    fn enter(&self, id: Id, mut stack: Stack, depth: usize, out: &mut Expansion) -> Option<()> {
        out.visit(&stack)?;
        if depth > STACK_MAX || stack.len() > STACK_MAX {
            return Some(());
        }
        let depth = depth + 1;
        let frame = Frame {
            node: id,
            at: 0,
            count: 0,
            gap: false,
        };
        match &self.nodes[id as usize] {
            Node::Text(text) if text.is_empty() => self.leave(stack, depth, out),
            Node::Text(_) | Node::Class(_) | Node::Until(_) | Node::Chars { .. } => {
                stack.push(frame);
                out.push(stack)
            }
            Node::Seq(list) => match list.as_slice() {
                [] => self.leave(stack, depth, out),
                [one] => self.enter(*one, stack, depth, out),
                [first, ..] => {
                    stack.push(frame);
                    self.enter(*first, stack, depth, out)
                }
            },
            Node::Alt(list) => {
                for &one in list {
                    self.enter(one, stack.clone(), depth, out)?;
                }
                Some(())
            }
            Node::Repeat { body, min, max, .. } => {
                if *min == 0 {
                    self.leave(stack.clone(), depth, out)?;
                }
                if *max > 0 {
                    stack.push(frame);
                    self.enter(*body, stack, depth, out)?;
                }
                Some(())
            }
            Node::Fields(fields) => {
                if fields.enough(0) {
                    self.leave(stack.clone(), depth, out)?;
                }
                self.choose(fields, frame, &stack, depth, out)
            }
        }
    }

    fn choose(
        &self,
        fields: &Fields,
        frame: Frame,
        stack: &Stack,
        depth: usize,
        out: &mut Expansion,
    ) -> Option<()> {
        for i in fields.open(frame.count, frame.at as usize) {
            let mut next = stack.clone();
            next.push(Frame {
                at: i as u32,
                gap: false,
                ..frame
            });
            self.enter(fields.body(i), next, depth, out)?;
        }
        Some(())
    }

    /// Vừa viết xong một nút: đi tiếp theo khung ở đỉnh.
    fn leave(&self, mut stack: Stack, depth: usize, out: &mut Expansion) -> Option<()> {
        out.visit(&stack)?;
        let Some(mut frame) = stack.pop() else {
            return out.push(stack);
        };
        match &self.nodes[frame.node as usize] {
            Node::Seq(list) => {
                frame.at += 1;
                let next = list[frame.at as usize];
                if frame.at as usize + 1 < list.len() {
                    stack.push(frame);
                }
                self.enter(next, stack, depth, out)?;
            }
            Node::Repeat {
                body,
                sep,
                min,
                max,
            } => {
                if frame.gap {
                    frame.gap = false;
                    stack.push(frame);
                    return self.enter(*body, stack, depth, out);
                }
                let done = frame.count + 1;
                if done >= u128::from(*min) {
                    self.leave(stack.clone(), depth, out)?;
                }
                if done < u128::from(*max) {
                    // Không có trần thì đếm quá `min` là thừa, chỉ làm các trạng thái giống nhau thành khác.
                    let endless = *max == u64::MAX;
                    frame.count = if endless {
                        done.min((*min).into())
                    } else {
                        done
                    };
                    frame.gap = true;
                    stack.push(frame);
                    self.enter(*sep, stack, depth, out)?;
                }
            }
            Node::Fields(fields) => {
                if frame.gap {
                    return self.choose(fields, frame, &stack, depth, out);
                }
                if (frame.at as usize) < fields.items.len() {
                    frame.count |= 1 << frame.at;
                    frame.at += 1;
                }
                if fields.enough(frame.count) {
                    self.leave(stack.clone(), depth, out)?;
                }
                if !fields.open(frame.count, frame.at as usize).is_empty() {
                    frame.gap = true;
                    stack.push(frame);
                    self.enter(fields.sep, stack, depth, out)?;
                }
            }
            _ => unreachable!("nút đợi byte không có nút con"),
        }
        Some(())
    }

    pub fn step(&self, state: &State, byte: u8) -> State {
        let mut out = Expansion::default();
        for stack in &state.0 {
            let Some(mut frame) = stack.last().copied() else {
                continue;
            };
            let done = match &self.nodes[frame.node as usize] {
                Node::Text(text) => {
                    if text[frame.at as usize] != byte {
                        continue;
                    }
                    frame.at += 1;
                    frame.at as usize == text.len()
                }
                Node::Class(set) => {
                    if set[usize::from(byte >> 6)] >> (byte & 63) & 1 == 0 {
                        continue;
                    }
                    true
                }
                Node::Until(mark) => {
                    frame.at = matched(mark, frame.at as usize, byte) as u32;
                    frame.at as usize == mark.len()
                }
                Node::Chars { min, max } => {
                    let plain = frame.at == chars::PLAIN;
                    if plain && byte == b'"' {
                        if frame.count < u128::from(*min) {
                            continue;
                        }
                        true
                    } else {
                        if plain && *max != u64::MAX && frame.count >= u128::from(*max) {
                            continue;
                        }
                        let Some((at, whole)) = in_string(frame.at, byte) else {
                            continue;
                        };
                        frame.at = at;
                        let cap = if *max == u64::MAX { *min } else { *max };
                        frame.count = (frame.count + u128::from(whole)).min(cap.into());
                        false
                    }
                }
                _ => unreachable!("đỉnh ngăn xếp phải là nút đợi byte"),
            };
            let mut next = stack.clone();
            let expanded = if done {
                next.pop();
                self.leave(next, 0, &mut out)
            } else {
                *next.last_mut().expect("vừa đọc đỉnh") = frame;
                out.push(next)
            };
            if expanded.is_none() {
                return State::default();
            }
        }
        let mut out = out.stacks;
        if out.len() > 1 {
            out.sort_unstable();
            out.dedup();
        }
        State(out)
    }

    /// Mỗi nhánh một ví dụ về chữ có thể đứng kế, để biết token cuối của đoạn bắt buộc có dính với nó không.
    /// `None`: kế đó là chữ tự do, dính hay không tuỳ model.
    pub fn samples(&self, state: &State) -> Option<Vec<String>> {
        let sample = |frame: &Frame| {
            Some(match &self.nodes[frame.node as usize] {
                Node::Text(text) => {
                    let rest = text[frame.at as usize..].utf8_chunks().next()?;
                    rest.valid().to_string()
                }
                Node::Class(set) => {
                    let word = set.iter().position(|&w| w != 0)?;
                    let byte = (word * 64) as u8 + set[word].trailing_zeros() as u8;
                    char::from(byte).to_string()
                }
                _ => return None,
            })
        };
        let tops = state.0.iter().filter_map(|stack| stack.last());
        let mut all = tops.map(sample).collect::<Option<Vec<_>>>()?;
        all.sort_unstable();
        all.dedup();
        Some(all)
    }

    pub fn feed(&self, state: &State, bytes: &[u8]) -> State {
        let mut state = state.clone();
        for &byte in bytes {
            state = self.step(&state, byte);
            if !state.alive() {
                break;
            }
        }
        state
    }

    /// Byte duy nhất được đứng kế, `None` khi có từ hai lựa chọn hoặc được dừng ở đây.
    fn only(&self, state: &State) -> Option<u8> {
        let mut found = None;
        for stack in &state.0 {
            let frame = stack.last()?;
            let byte = match &self.nodes[frame.node as usize] {
                Node::Text(text) => text[frame.at as usize],
                Node::Class(set) if set.iter().map(|w| w.count_ones()).sum::<u32>() == 1 => {
                    let word = set.iter().position(|&w| w != 0)?;
                    (word * 64) as u8 + set[word].trailing_zeros() as u8
                }
                _ => return None,
            };
            if found.is_some_and(|old| old != byte) {
                return None;
            }
            found = Some(byte);
        }
        found
    }

    /// Đoạn chắc chắn phải viết kế tiếp, tối đa `most` byte, và trạng thái sau nó.
    pub fn forced(&self, state: &State, most: usize) -> (Vec<u8>, State) {
        let (mut out, mut state) = (Vec::new(), state.clone());
        while out.len() < most
            && let Some(byte) = self.only(&state)
        {
            state = self.step(&state, byte);
            if !state.alive() {
                return (Vec::new(), state);
            }
            out.push(byte);
        }
        (out, state)
    }
}

/// Số byte đầu của `mark` đã khớp, sau khi đọc thêm `byte`.
fn matched(mark: &[u8], at: usize, byte: u8) -> usize {
    let mut seen = mark[..at].to_vec();
    seen.push(byte);
    (0..=seen.len())
        .rev()
        .find(|&n| seen.ends_with(&mark[..n]))
        .unwrap_or(0)
}

/// Object nhiều trường hơn mức này thì không ép được.
pub(super) fn fits(fields: usize) -> bool {
    fields <= FIELDS_MAX
}
