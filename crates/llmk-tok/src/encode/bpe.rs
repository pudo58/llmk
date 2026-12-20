use super::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

struct Node {
    id: u32,
    prev: usize,
    next: usize,
    version: usize,
}

// Thứ tự trường quyết định ưu tiên trong heap, trước hết là rank rồi vị trí trái.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    rank: u32,
    left: usize,
    right: usize,
    versions: (usize, usize),
    out: u32,
}

#[derive(Default)]
pub(super) struct Bpe {
    nodes: Vec<Node>,
    heap: BinaryHeap<Reverse<Candidate>>,
}

impl Bpe {
    /// Cả hai đầu danh sách dùng độ dài đoạn làm chỉ số ngoài mảng.
    pub(super) fn run(
        &mut self,
        tok: &Tokenizer,
        bytes: &[u8],
        emit: &mut impl FnMut(u32) -> Result<(), TokError>,
    ) -> Result<(), TokError> {
        let n = bytes.len();
        self.nodes.clear();
        self.heap.clear();
        self.nodes.try_reserve(n)?;
        for (i, &byte) in bytes.iter().enumerate() {
            self.nodes.push(Node {
                id: tok.byte_id(byte),
                prev: if i == 0 { n } else { i - 1 },
                next: i + 1,
                version: 0,
            });
        }
        for i in 1..n {
            self.offer(tok, i - 1, i)?;
        }

        while let Some(Reverse(pair)) = self.heap.pop() {
            let (l, r) = (pair.left, pair.right);
            let left = &self.nodes[l];
            let right = &self.nodes[r];
            if left.next != r || pair.versions != (left.version, right.version) {
                continue;
            }
            let (prev, next) = (left.prev, right.next);
            // Chỉ hai nút đổi nội dung. Các cặp khác kề prev và next vẫn hợp lệ.
            self.nodes[l].id = pair.out;
            self.nodes[l].version += 1;
            self.nodes[r].version += 1;
            self.nodes[l].next = next;
            if next < n {
                self.nodes[next].prev = l;
                self.offer(tok, l, next)?;
            }
            if prev < n {
                self.offer(tok, prev, l)?;
            }
        }

        let mut i = 0;
        while i < n {
            emit(self.nodes[i].id)?;
            i = self.nodes[i].next;
        }
        Ok(())
    }

    fn offer(&mut self, tok: &Tokenizer, left: usize, right: usize) -> Result<(), TokError> {
        let a = &self.nodes[left];
        let b = &self.nodes[right];
        if let Some((rank, out)) = tok.merge(a.id, b.id) {
            self.heap.try_reserve(1)?;
            self.heap.push(Reverse(Candidate {
                rank,
                left,
                right,
                versions: (a.version, b.version),
                out,
            }));
        }
        Ok(())
    }
}
