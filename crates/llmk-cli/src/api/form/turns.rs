//! Khuôn cho câu trả lời chia lượt của gpt-oss: đầu lượt phải nêu đúng tên một tool đã khai báo, và phần sau
//! `<|message|>` theo khuôn của tool đó hay của `response_format`.

use llmk_consts::tok::chat::{ANALYSIS, ASSISTANT, COMMENTARY, FINAL, FUNCTIONS, TO};
use llmk_tok::{Turn, TurnMarks};

use super::super::tools::Tools;
use super::grammar::{Grammar, State};
use super::{Phase, call};

#[derive(Debug)]
pub(super) struct Turns {
    pub marks: TurnMarks,
    /// Tên và khuôn tham số của từng tool. `None`: không ép được, để tham số tự do.
    tools: Vec<(String, Option<State>)>,
    /// Có `response_format`: chỉ mở các kênh đã biết, và `final` phải theo khuôn.
    strict: bool,
}

/// Phần tên đang viết sau `to`, khi chưa biết đã hết tên hay chưa.
fn target(head: &str) -> Option<&str> {
    let to = TO.trim_end_matches('=');
    let mut found = head.match_indices(to);
    let (at, _) = found.find(|(at, _)| head[..*at].ends_with(' '))?;
    let rest = &head[at + to.len()..];
    (!rest.contains(' ')).then_some(rest)
}

impl Turns {
    pub fn new(grammar: &mut Grammar, marks: TurnMarks, tools: &Tools, strict: bool) -> Self {
        let each = tools.specs.iter().map(|spec| {
            let root = call::arguments(grammar, spec);
            (spec.name.clone(), root.map(|root| grammar.start(root)))
        });
        Self {
            marks,
            tools: each.collect(),
            strict,
        }
    }

    /// Đang viết tên tool, hoặc tên kênh khi `strict`.
    pub fn binds(&self, head: &str) -> bool {
        self.strict || target(head).is_some()
    }

    fn known(&self, name: &str) -> bool {
        self.tools.iter().any(|(tool, _)| tool == name)
    }

    /// `head` còn có thể thành một đầu lượt đúng.
    fn fits(&self, head: &str) -> bool {
        if let Some(name) = target(head) {
            let mut names = self.tools.iter().map(|(name, _)| name);
            return names.any(|tool| format!("={FUNCTIONS}{tool}").starts_with(name));
        }
        if let Turn::Call(name) = Turn::of(head) {
            return self.known(name);
        }
        let seen = head.trim_start();
        let Some(seen) = seen.strip_prefix(ASSISTANT) else {
            return !self.strict || ASSISTANT.starts_with(seen) || self.channel(seen);
        };
        !self.strict || self.channel(seen.trim_start())
    }

    /// `seen` là phần đầu của một tên kênh. `commentary` chỉ để gọi tool.
    fn channel(&self, seen: &str) -> bool {
        let call = format!("{COMMENTARY} {}", TO.trim_end_matches('='));
        let mut names = [ANALYSIS, FINAL].into_iter();
        names.any(|name| name.starts_with(seen) || seen.trim_end() == name)
            || !self.tools.is_empty() && (call.starts_with(seen) || seen.trim_end() == COMMENTARY)
    }

    /// Tên trong `head` đã trọn, hoặc `head` không gọi tool nào.
    fn settled(&self, head: &str) -> bool {
        match Turn::of(head) {
            Turn::Call(name) => self.known(name),
            _ => target(head).is_none(),
        }
    }

    /// Phần sau `head` khi nhận `id`; `piece` là byte của nó, `None` với token điều khiển.
    pub fn head(
        &self,
        head: &str,
        id: u32,
        piece: Option<&[u8]>,
        answer: Option<&State>,
    ) -> Option<Phase> {
        if let Some(piece) = piece {
            let head = head.to_string() + &String::from_utf8_lossy(piece);
            // Tên có dấu có thể bị cắt giữa một ký tự: khi đó không so được, cứ cho qua.
            let cut = head.contains(char::REPLACEMENT_CHARACTER);
            return (cut || self.fits(&head)).then_some(Phase::Head(head));
        }
        if !self.settled(head) {
            return None;
        }
        if id != self.marks.message {
            return Some(Phase::Head(format!("{head} ")));
        }
        match (Turn::of(head), answer) {
            (Turn::Call(name), _) => {
                let tool = self.tools.iter().find(|(tool, _)| tool == name);
                let start = tool.and_then(|(_, start)| start.clone());
                Some(start.map_or(Phase::Free, Phase::Call))
            }
            (Turn::Answer, Some(start)) => head
                .contains(FINAL)
                .then(|| Phase::Answer(start.clone(), 0)),
            _ => Some(Phase::Free),
        }
    }
}
