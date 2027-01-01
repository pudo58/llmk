use super::*;

#[test]
fn gen_lines_are_parsed_strictly() {
    assert_eq!(parse_gen("gen 4 1 2 3"), Ok((4, vec![1, 2, 3], false)));
    assert_eq!(parse_gen("  gen   1   7 "), Ok((1, vec![7], false)));
    assert_eq!(parse_gen("next 2 5 6"), Ok((2, vec![5, 6], true)));
    for bad in [
        "",
        "run 4 1",
        "gen",
        "gen 0 1",
        "gen x 1",
        "gen 4",
        "gen 4 1 -2",
        "gen 4 1 2.5",
    ] {
        assert!(parse_gen(bad).is_err(), "{bad}");
    }
    assert_eq!(reply("ok", &[]), "ok");
    assert_eq!(reply("stopped", &[5, 6]), "stopped 5 6");
}

#[test]
fn payload_starts_after_one_space() {
    let on = Some(Thinking::default());
    let off = Some(Thinking::Off);
    for (line, thinking, payload) in [
        ("text 4", None, ""),
        ("text 4 ", None, ""),
        (" \ttext 4   A \t \r\n", None, "  A \t "),
        ("text 4 \t\r\r\n", None, "\t\r"),
        ("text 4 a\rb\r", None, "a\rb"),
        ("chat 4 on", on, ""),
        ("chat 4 off ", off, ""),
        ("\tchat 4 off  \tHà\\n \r\n", off, " \tHà\n "),
        ("chat 4 on \\t\\\\", on, "\t\\"),
    ] {
        assert_eq!(
            parse_text(command_line(line)),
            Ok(Some(TextCmd {
                max_new: 4,
                thinking,
                payload: payload.into()
            })),
            "{line:?}"
        );
    }
}

#[test]
fn rejects_invalid_fields() {
    for line in [
        "text",
        "text\t4 x",
        "chat\t4 on x",
        "text\u{a0}4 x",
        "text  4 x",
        "text 4\tx",
        "text 0",
        "text -1 x",
        "text x",
        "text 4294967296 a",
        "chat",
        "chat 4",
        "chat 4 On a",
        "chat 0 on",
        "chat  4 on x",
        "chat 4  off x",
        "chat 4\ton a",
        "chat 4 on\tx",
        "chat 4 on\\n",
        "text 4 \\q",
        "chat 4 off a\\",
    ] {
        assert!(parse_text(line).is_err(), "{line:?}");
    }
}

#[test]
fn exactly_four_escapes_round_trip() {
    let text = " Hà🙂\n\r\t\\n\\\0\x08\x0c\x1f ";
    let escaped = " Hà🙂\\n\\r\\t\\\\n\\\\\0\x08\x0c\x1f ";
    for (finish, head) in [
        (Finish::MaxNew, "ok-text"),
        (Finish::End, "ok-text"),
        (Finish::Ctx, "full-text"),
        (Finish::Stopped, "stopped-text"),
    ] {
        let line = text_reply(text, None, finish).unwrap();
        assert_eq!(line, format!("{head} {escaped}"));
        assert_eq!(unescape(line.split_once(' ').unwrap().1).unwrap(), text);
        assert_eq!(text_reply("", None, finish).unwrap(), head);
    }
    for bad in ["\\", "a\\", "\\0", "\\u1234", "\\ ", "\\🙂", "\\\t"] {
        assert!(unescape(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn unfinished_thinking_is_never_sent() {
    for (finish, fix) in [
        (Finish::MaxNew, "tăng MAX_NEW"),
        (Finish::Ctx, "hết ctx, tăng --ctx của serve"),
        (Finish::End, "model dừng trước thẻ đóng, thử tắt thinking"),
    ] {
        assert_eq!(
            text_reply("", Some(3), finish),
            Err(format!("chưa hết phần thinking sau 3 token, {fix}"))
        );
    }
    assert_eq!(
        text_reply("", Some(3), Finish::Stopped).unwrap(),
        "stopped-text"
    );
}

#[test]
fn a_bad_line_does_not_end_the_stream() {
    let mut got = Vec::new();
    let raw = b"\xef\xbb\xbfgen 1 2\r\n\n  \r\nchat 1 off ch\xe0o\nstop\nquit";
    read_commands(&mut &raw[..], |input| {
        got.push(input);
        true
    });
    let line = |s: &str| Input::Line(s.into());
    assert_eq!(
        got,
        [
            line("gen 1 2\r\n"),
            Input::NotUtf8,
            line("stop\n"),
            line("quit")
        ]
    );
}

#[test]
fn a_read_error_is_reported_after_earlier_lines() {
    struct Broken;
    impl std::io::Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("đứt"))
        }
    }
    let mut source = std::io::BufReader::new(std::io::Read::chain(&b"gen 1 2\n"[..], Broken));
    let mut got = Vec::new();
    read_commands(&mut source, |input| {
        got.push(input);
        true
    });
    assert_eq!(
        got,
        [Input::Line("gen 1 2\n".into()), Input::Failed("đứt".into())]
    );
}
