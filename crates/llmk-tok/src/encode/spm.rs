//! Ghép mảnh kiểu SentencePiece (Llama 2, Mistral): bắt đầu từ từng ký tự, mỗi lần ghép hai mảnh kề nhau thành
//! mảnh có điểm cao nhất trong vocab, hoà thì lấy bên trái. Ký tự ngoài vocab viết bằng token byte.

use super::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

struct Node {
    start: usize,
    end: usize,
    prev: usize,
    next: usize,
}

// Thứ tự trường quyết định ưu tiên: hạng điểm rồi vị trí trái. `len` để nhận ra cặp đã cũ.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    rank: u32,
    left: usize,
    right: usize,
    len: usize,
}

#[derive(Default)]
pub(super) struct Spm {
    nodes: Vec<Node>,
    heap: BinaryHeap<Reverse<Candidate>>,
}

impl Spm {
    /// `text` chưa có dấu cách mà tokenizer tự thêm ở đầu.
    pub(super) fn run(
        &mut self,
        tok: &Tokenizer,
        text: &str,
        emit: &mut impl FnMut(u32) -> Result<(), TokError>,
    ) -> Result<(), TokError> {
        let mut padded = String::new();
        if tok.space_first && !text.is_empty() {
            padded.try_reserve(text.len() + 1)?;
            padded.push(' ');
        }
        padded.push_str(text);
        // U+2581 trong văn bản là một với dấu cách, như bảng mảnh.
        let text = padded.replace(SPM_SPACE, " ");
        let bytes = text.as_bytes();
        self.nodes.clear();
        self.heap.clear();
        self.nodes.try_reserve(text.chars().count())?;
        for (start, ch) in text.char_indices() {
            let at = self.nodes.len();
            self.nodes.push(Node {
                start,
                end: start + ch.len_utf8(),
                prev: at.wrapping_sub(1),
                next: at + 1,
            });
        }
        let n = self.nodes.len();
        for right in 1..n {
            self.offer(tok, bytes, right - 1, right)?;
        }
        while let Some(Reverse(pair)) = self.heap.pop() {
            let (l, r) = (pair.left, pair.right);
            // Mảnh đã bị ghép vào bên trái thì `start == end`.
            let (left, right) = (&self.nodes[l], &self.nodes[r]);
            let live = left.start < left.end && right.start < right.end && left.next == r;
            if !live || right.end - left.start != pair.len {
                continue;
            }
            let (prev, next, end) = (left.prev, right.next, right.end);
            self.nodes[l].end = end;
            self.nodes[l].next = next;
            self.nodes[r].start = end;
            if next < n {
                self.nodes[next].prev = l;
                self.offer(tok, bytes, l, next)?;
            }
            if prev < n {
                self.offer(tok, bytes, prev, l)?;
            }
        }
        let mut at = 0;
        while at < n {
            let piece = &bytes[self.nodes[at].start..self.nodes[at].end];
            match tok.whole(piece) {
                Some(id) => emit(id)?,
                None => {
                    for &byte in piece {
                        emit(tok.byte_id(byte))?;
                    }
                }
            }
            at = self.nodes[at].next;
        }
        Ok(())
    }

    fn offer(
        &mut self,
        tok: &Tokenizer,
        bytes: &[u8],
        left: usize,
        right: usize,
    ) -> Result<(), TokError> {
        let (start, end) = (self.nodes[left].start, self.nodes[right].end);
        if end - start > tok.max_piece_len {
            return Ok(());
        }
        if let Some(id) = tok.whole(&bytes[start..end]) {
            self.heap.try_reserve(1)?;
            self.heap.push(Reverse(Candidate {
                rank: tok.ranks[id as usize],
                left,
                right,
                len: end - start,
            }));
        }
        Ok(())
    }
}
