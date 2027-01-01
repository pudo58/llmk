use super::*;
use std::collections::HashMap;

fn data(key: &'static str, index: usize, detail: &'static str) -> TokError {
    TokError::Data { key, index, detail }
}

/// Các hàm meta_* lấy giá trị đầu tiên, nên phải loại khoá trùng trước khi đọc.
fn present(index: &GgufIndex, key: &'static str) -> Result<bool, TokError> {
    let mut found = index.metadata.iter().filter(|(name, _)| name == key);
    let exists = found.next().is_some();
    if found.next().is_some() {
        return Err(data(key, 1, llmk_env::tr!("lặp khoá", "duplicate key")));
    }
    Ok(exists)
}

fn flag(index: &GgufIndex, key: &'static str) -> Result<bool, TokError> {
    if !present(index, key)? {
        return Ok(false);
    }
    index
        .meta_bool(key)
        .ok_or(data(key, 0, llmk_env::tr!("cần bool", "needs a bool")))
}

/// Token mở đầu prompt của Llama 3 và SentencePiece, trừ khi file tắt hẳn.
fn bos(index: &GgufIndex, pre: Pre, types: &[u8]) -> Result<Option<u32>, TokError> {
    if !matches!(pre, Pre::Llama3 | Pre::Spm)
        || (present(index, ADD_BOS)? && !flag(index, ADD_BOS)?)
    {
        return Ok(None);
    }
    let id = index.meta_u64(BOS).and_then(|id| u32::try_from(id).ok());
    match id.filter(|&id| types.get(id as usize) == Some(&CONTROL)) {
        Some(id) => Ok(Some(id)),
        None => Err(data(
            BOS,
            0,
            llmk_env::tr!("cần ID của token control", "needs a control token ID"),
        )),
    }
}

fn profile(index: &GgufIndex) -> Result<Profile, TokError> {
    let need = |keys: &[&'static str]| {
        for &key in keys {
            if !present(index, key)? {
                return Err(TokError::Missing(key));
            }
        }
        Ok(())
    };
    need(&[MODEL])?;
    let spm = match index.meta_str(MODEL).ok_or(data(
        MODEL,
        0,
        llmk_env::tr!("cần chuỗi", "needs a string"),
    ))? {
        "gpt2" => false,
        "llama" => true,
        _ => return Err(TokError::Unsupported(MODEL)),
    };
    need(&[EOS, TOKENS, TOKEN_TYPE])?;
    if spm {
        need(&[SCORES])?;
        if flag(index, ADD_EOS)? {
            return Err(TokError::Unsupported(ADD_EOS));
        }
        return Ok(Profile {
            pre: Pre::Spm,
            nfc: false,
        });
    }
    need(&[PRE, MERGES])?;
    let pre = match index.meta_str(PRE).ok_or(data(
        PRE,
        0,
        llmk_env::tr!("cần chuỗi", "needs a string"),
    ))? {
        "qwen4" => Pre::WholeFirst,
        "qwen35" => Pre::MergeOnly,
        "qwen2" => Pre::MergeNoMarks,
        "gpt-4o" => Pre::O200k,
        "llama-bpe" | "llama3" | "llama-v3" => Pre::Llama3,
        _ => return Err(TokError::Unsupported(PRE)),
    };
    for key in [ADD_BOS, ADD_EOS] {
        if flag(index, key)? && (key, pre) != (ADD_BOS, Pre::Llama3) {
            return Err(TokError::Unsupported(key));
        }
    }
    Ok(Profile {
        pre,
        nfc: flag(index, NFC)?,
    })
}

/// Mỗi ký hiệu chỉ sinh một byte, kể cả khi bản thân ký hiệu chiếm hai byte UTF-8.
fn append_symbols(
    out: &mut Vec<u8>,
    text: &str,
    key: &'static str,
    i: usize,
) -> Result<(), TokError> {
    out.try_reserve(text.len())?;
    for ch in text.chars() {
        let byte = GPT2_BYTE.get(ch as usize).copied().flatten().ok_or(data(
            key,
            i,
            llmk_env::tr!(
                "ký tự ngoài bảng GPT-2",
                "character outside the GPT-2 table"
            ),
        ))?;
        out.push(byte);
    }
    Ok(())
}

/// Hạng điểm của từng ID, điểm cao đứng trước; điểm bằng nhau thì cùng hạng.
fn ranks(index: &GgufIndex, len: usize) -> Result<Vec<u32>, TokError> {
    let scores = index.meta_f32s(SCORES).ok_or(data(
        SCORES,
        0,
        llmk_env::tr!("cần mảng f32", "needs an f32 array"),
    ))?;
    if scores.len() != len || scores.iter().any(|s| s.is_nan()) {
        return Err(data(
            SCORES,
            scores.len().min(len),
            llmk_env::tr!(
                "số điểm khác số token",
                "score count differs from token count"
            ),
        ));
    }
    let mut order: Vec<usize> = (0..len).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut ranks = vec![0; len];
    for pair in order.windows(2) {
        ranks[pair[1]] = ranks[pair[0]] + u32::from(scores[pair[0]] != scores[pair[1]]);
    }
    Ok(ranks)
}

fn vocab(index: &GgufIndex) -> Result<Tokenizer, TokError> {
    let profile = profile(index)?;
    let spm = profile.pre == Pre::Spm;
    let tokens = index.meta_strings(TOKENS)?;
    let raw = index.meta_i32s(TOKEN_TYPE).ok_or(data(
        TOKEN_TYPE,
        0,
        llmk_env::tr!("cần mảng i32", "needs an i32 array"),
    ))?;
    let len = tokens.len();
    if raw.len() != len {
        return Err(data(
            TOKEN_TYPE,
            raw.len().min(len),
            llmk_env::tr!(
                "số loại khác số token",
                "type count differs from token count"
            ),
        ));
    }
    let mut types = Vec::new();
    let mut offsets = Vec::new();
    let mut pieces = Vec::new();
    types.try_reserve_exact(len)?;
    offsets.try_reserve_exact(len + 1)?;
    offsets.push(0);
    for (i, (token, kind)) in tokens.into_iter().zip(raw).enumerate() {
        let kind = match u8::try_from(kind) {
            Ok(k @ (NORMAL | CONTROL | USER_DEFINED | UNUSED)) => k,
            // `<unk>` không bao giờ được mã hoá ra, và ẩn khi hiển thị.
            Ok(UNKNOWN) if spm => CONTROL,
            Ok(BYTE) if spm => BYTE,
            _ => {
                return Err(data(
                    TOKEN_TYPE,
                    i,
                    llmk_env::tr!("loại token lạ", "unknown token type"),
                ));
            }
        };
        if kind == BYTE {
            let hex = token.strip_prefix("<0x").and_then(|t| t.strip_suffix('>'));
            let byte = hex.and_then(|hex| u8::from_str_radix(hex, 16).ok());
            pieces.push(byte.ok_or(data(
                TOKENS,
                i,
                llmk_env::tr!(
                    "token byte cần dạng <0xNN>",
                    "byte token needs the form <0xNN>"
                ),
            ))?);
        } else if kind == NORMAL && spm {
            pieces.extend_from_slice(token.replace(SPM_SPACE, " ").as_bytes());
        } else if kind == NORMAL {
            append_symbols(&mut pieces, token, TOKENS, i)?;
        } else {
            pieces.try_reserve(token.len())?;
            pieces.extend_from_slice(token.as_bytes());
        }
        types.push(kind);
        offsets.push(u32::try_from(pieces.len()).map_err(|_| {
            data(
                TOKENS,
                i,
                llmk_env::tr!("offset vượt u32", "offset exceeds u32"),
            )
        })?);
    }
    let eos = index
        .meta_u64(EOS)
        .and_then(|id| u32::try_from(id).ok())
        .ok_or(data(EOS, 0, llmk_env::tr!("cần ID u32", "needs a u32 ID")))?;
    match types.get(eos as usize) {
        Some(&CONTROL) => {}
        Some(_) => {
            return Err(data(
                EOS,
                eos as usize,
                llmk_env::tr!("EOS phải là control", "EOS must be control"),
            ));
        }
        None => {
            return Err(data(
                EOS,
                eos as usize,
                llmk_env::tr!("EOS ngoài vocab", "EOS is outside the vocab"),
            ));
        }
    }
    pieces.shrink_to_fit();
    Ok(Tokenizer {
        bos: bos(index, profile.pre, &types)?,
        profile,
        chat_kind: chat::identify(index),
        eos,
        ends: vec![eos],
        pieces,
        offsets,
        types,
        byte_id: [0; BYTE_COUNT],
        whole: Vec::new(),
        max_piece_len: 0,
        ranks: if spm { ranks(index, len)? } else { Vec::new() },
        space_first: spm && (!present(index, SPACE_FIRST)? || flag(index, SPACE_FIRST)?),
        specials: std::array::from_fn(|_| Vec::new()),
        merges: Vec::new(),
    })
}

pub(super) fn build(index: &GgufIndex) -> Result<Tokenizer, TokError> {
    let mut tok = vocab(index)?;
    let mut ids = HashMap::new();
    ids.try_reserve(tok.vocab_len())?;
    let mut whole = Vec::new();
    let mut max_piece_len = 0;
    let mut specials = std::array::from_fn(|_| Vec::new());
    let mut ends = vec![tok.eos];
    whole.try_reserve_exact(tok.types.iter().filter(|&&k| k == NORMAL).count())?;
    for (i, &kind) in tok.types.iter().enumerate() {
        let id = u32::try_from(i)
            .map_err(|_| data(TOKENS, i, llmk_env::tr!("ID vượt u32", "ID exceeds u32")))?;
        let bytes = tok.bytes(id);
        if kind == NORMAL {
            max_piece_len = max_piece_len.max(bytes.len());
            if ids.insert(bytes, id).is_some() {
                return Err(data(
                    TOKENS,
                    i,
                    llmk_env::tr!("trùng mảnh thường", "duplicate normal piece"),
                ));
            }
            whole.push(id);
        } else if matches!(kind, CONTROL | USER_DEFINED)
            && let Some(&first) = bytes.first()
        {
            let group = &mut specials[first as usize];
            group.try_reserve(1)?;
            group.push(id);
            if kind == CONTROL && id != tok.eos && END_NAMES.contains(&bytes) {
                ends.push(id);
            }
        }
    }
    let mut byte_id = [0; BYTE_COUNT];
    if tok.profile.pre == Pre::Spm {
        ids.clear();
        let raw = (0..tok.types.len()).filter(|&i| tok.types[i] == BYTE);
        ids.extend(raw.map(|i| (tok.bytes(i as u32), i as u32)));
    }
    for (byte, id) in byte_id.iter_mut().enumerate() {
        *id = *ids.get(&[byte as u8][..]).ok_or(data(
            TOKENS,
            byte,
            llmk_env::tr!("thiếu token cho byte này", "missing token for this byte"),
        ))?;
    }
    let merges = match tok.profile.pre {
        Pre::Spm => Vec::new(),
        _ => read_merges(index, &ids)?,
    };
    drop(ids);
    whole.sort_unstable_by(|&a, &b| tok.bytes(a).cmp(tok.bytes(b)));
    tok.ends = ends;
    tok.byte_id = byte_id;
    tok.whole = whole;
    tok.max_piece_len = max_piece_len;
    for group in &mut specials {
        group.sort_unstable_by_key(|&id| (std::cmp::Reverse(tok.bytes(id).len()), id));
    }
    tok.specials = specials;
    tok.merges = merges;
    Ok(tok)
}

/// Hai vế dùng chung bộ đệm để tra luôn đích bằng toàn bộ lát byte.
fn read_merges(index: &GgufIndex, ids: &HashMap<&[u8], u32>) -> Result<Vec<Merge>, TokError> {
    let rules = index.meta_strings(MERGES)?;
    let mut merges = Vec::new();
    merges.try_reserve_exact(rules.len())?;
    let mut joined = Vec::new();
    for (i, rule) in rules.into_iter().enumerate() {
        let bad = |detail| data(MERGES, i, detail);
        let (left, right) = rule
            .split_once(' ')
            .ok_or(bad(llmk_env::tr!("thiếu dấu cách", "missing space")))?;
        if left.is_empty() || right.is_empty() || right.contains(' ') {
            return Err(bad(llmk_env::tr!(
                "cần hai vế cách nhau đúng một dấu cách",
                "needs two sides separated by exactly one space"
            )));
        }
        joined.clear();
        append_symbols(&mut joined, left, MERGES, i)?;
        let mid = joined.len();
        append_symbols(&mut joined, right, MERGES, i)?;
        let left = *ids
            .get(&joined[..mid])
            .ok_or(bad(llmk_env::tr!("thiếu token trái", "missing left token")))?;
        let right = *ids.get(&joined[mid..]).ok_or(bad(llmk_env::tr!(
            "thiếu token phải",
            "missing right token"
        )))?;
        let out = *ids.get(joined.as_slice()).ok_or(bad(llmk_env::tr!(
            "thiếu token đích",
            "missing target token"
        )))?;
        let rank = u32::try_from(i)
            .map_err(|_| bad(llmk_env::tr!("rank vượt u32", "rank exceeds u32")))?;
        merges.push(Merge {
            pair: (left, right),
            rank,
            out,
        });
    }
    // Sắp thêm theo rank để luôn báo lần lặp sau.
    merges.sort_unstable_by_key(|m| (m.pair, m.rank));
    for pair in merges.windows(2) {
        if pair[0].pair == pair[1].pair {
            return Err(data(
                MERGES,
                pair[1].rank as usize,
                llmk_env::tr!("trùng cặp merge", "duplicate merge pair"),
            ));
        }
    }
    Ok(merges)
}
