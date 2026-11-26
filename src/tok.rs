//! Qwen2's byte-level BPE tokenizer as `transformers` builds it from vocab.json + merges.txt + tokenizer_config.json:
//! added tokens split out first, the Qwen2 pre-tokenisation pattern, the GPT-2 byte-to-character map, BPE over
//! those characters. No BOS/EOS is added.
//!
//! Not reproduced: the NFC normaliser (text is expected in NFC, as typed text is), and `\p{L}` is read as Rust's
//! `char::is_alphabetic` (Unicode Alphabetic, which also takes letter numbers such as Ⅻ and a few combining marks).
//! Checked against transformers with `kyukancho dev tok` (scripts/trace_tokens.py): 1036 Japanese texts and 56
//! texts in many scripts, all identical except decomposed accents (NFC) and Thai vowel signs (a mark, not \p{L}).
use crate::gpu::R;
use crate::json::{Json, parse_json};
use std::collections::HashMap;

/// Whether the text has combining marks that NFC would compose (decomposed accents, or the separate dakuten that macOS
/// file names use): `transformers` composes them first, this tokenizer does not.
pub fn has_combining(s: &str) -> bool {
    s.chars().any(|c| matches!(c as u32, 0x300..=0x36F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F | 0x3099 | 0x309A))
}

pub struct Tok {
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // pair -> (rank, merged id)
    added: Vec<(String, u32)>,               // longest first
    byte_char: [char; 256],
}

/// Token ids are bounded so that a malformed file cannot make tables huge.
const MAX_ID: u32 = 1 << 24;

/// GPT-2's `bytes_to_unicode`: printable bytes map to themselves, the others to U+0100 onwards in byte order.
fn byte_chars() -> [char; 256] {
    let keep = |b: u32| (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
    let mut m = ['\0'; 256];
    let mut n = 0;
    for b in 0..256u32 {
        m[b as usize] = if keep(b) {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    m
}

impl Tok {
    pub fn load(model_dir: &str) -> R<Self> {
        let read = |f: &str| std::fs::read(format!("{model_dir}/{f}")).map_err(|e| format!("{model_dir}/{f}: {e}"));
        let Json::Obj(v) = parse_json(&read("vocab.json")?)? else { return Err("vocab.json: not an object".into()) };
        let mut vocab = HashMap::with_capacity(v.len());
        for (s, id) in v {
            let id = id.uint().filter(|&n| n < MAX_ID as usize).ok_or_else(|| format!("vocab.json: bad id for {s:?}"))?;
            vocab.insert(s, id as u32);
        }
        let mut added = vec![];
        if let Some(Json::Obj(dec)) = parse_json(&read("tokenizer_config.json")?)?.get("added_tokens_decoder") {
            for (id, t) in dec {
                let id = id.parse::<u32>().ok().filter(|&n| n < MAX_ID);
                let s = t.get("content").and_then(|c| c.str()).filter(|s| !s.is_empty());
                let (Some(id), Some(s)) = (id, s) else { return Err("tokenizer_config.json: bad added token".into()) };
                added.push((s.to_string(), id));
                vocab.insert(s.to_string(), id);
            }
        }
        added.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let merges_txt = String::from_utf8(read("merges.txt")?)?;
        let mut merges = HashMap::new();
        let mut rank = 0u32;
        for line in merges_txt.lines() {
            if line.starts_with("#version") || line.trim().is_empty() {
                continue;
            }
            let Some((a, b)) = line.split_once(' ') else { return Err(format!("merges.txt: bad line {line:?}").into()) };
            if let (Some(&ia), Some(&ib), Some(&im)) = (vocab.get(a), vocab.get(b), vocab.get(&format!("{a}{b}"))) {
                merges.entry((ia, ib)).or_insert((rank, im));
            }
            rank += 1;
        }
        Ok(Tok { vocab, merges, added, byte_char: byte_chars() })
    }

    /// BPE over one pre-token; appends token ids.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) -> R<()> {
        let mut sym = Vec::with_capacity(piece.len());
        for b in piece.bytes() {
            let c = self.byte_char[b as usize].to_string();
            sym.push(*self.vocab.get(&c).ok_or_else(|| format!("vocab.json: no token for byte {b:#04x}"))?);
        }
        // repeatedly merge the lowest-ranked adjacent pair (the leftmost on ties)
        loop {
            let best = sym.windows(2).enumerate().filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(r, id)| (r, i, id))).min();
            let Some((_, i, id)) = best else { break };
            sym[i] = id;
            sym.remove(i + 1);
        }
        out.extend(sym);
        Ok(())
    }

    pub fn encode(&self, text: &str) -> R<Vec<i32>> {
        let mut out = vec![];
        let mut rest = text;
        while !rest.is_empty() {
            // the earliest added token, the longest one at that position
            let hit = self.added.iter().filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, std::cmp::Reverse(s.len()), *id))).min();
            let (seg, after) = match hit {
                Some((p, std::cmp::Reverse(len), _)) => (&rest[..p], &rest[p + len..]),
                None => (rest, ""),
            };
            for piece in pretokenize(seg) {
                self.bpe(piece, &mut out)?;
            }
            if let Some((_, _, id)) = hit {
                out.push(id);
            }
            rest = after;
        }
        Ok(out.into_iter().map(|i| i as i32).collect())
    }
}

fn is_l(c: char) -> bool {
    c.is_alphabetic()
}
fn is_n(c: char) -> bool {
    c.is_numeric()
}
fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Qwen2's pattern, alternatives tried in order at each position:
///   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
pub fn pretokenize(s: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| cs.get(i).map(|&(_, c)| c);
    let byte = |i: usize| if i < n { cs[i].0 } else { s.len() };
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        let c = cs[i].1;
        let end = (|| {
            // contractions
            if c == '\'' {
                for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
                    let k = suf.len();
                    if (0..k).all(|j| at(i + 1 + j).is_some_and(|x| x.to_ascii_lowercase() == suf.as_bytes()[j] as char)) {
                        return i + 1 + k;
                    }
                }
            }
            // [^\r\n\p{L}\p{N}]?\p{L}+
            let run_l = |mut j: usize| {
                while at(j).is_some_and(is_l) {
                    j += 1;
                }
                j
            };
            if is_l(c) {
                return run_l(i);
            }
            if !is_nl(c) && !is_n(c) && at(i + 1).is_some_and(is_l) {
                return run_l(i + 1);
            }
            if is_n(c) {
                return i + 1;
            }
            // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
            let punct = |x: char| !x.is_whitespace() && !is_l(x) && !is_n(x);
            let j0 = if c == ' ' { i + 1 } else { i };
            if at(j0).is_some_and(punct) {
                let mut j = j0;
                while at(j).is_some_and(punct) {
                    j += 1;
                }
                while at(j).is_some_and(is_nl) {
                    j += 1;
                }
                return j;
            }
            // whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
            let mut j = i;
            while at(j).is_some_and(char::is_whitespace) {
                j += 1;
            }
            if let Some(last_nl) = (i..j).rev().find(|&k| is_nl(cs[k].1)) {
                return last_nl + 1;
            }
            if j == n || j - i == 1 { j } else { j - 1 }
        })();
        out.push(&s[byte(i)..byte(end)]);
        i = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_splits_like_qwen2() {
        assert_eq!(
            pretokenize("Hello world's 3.14!!\n\nnext  line  "),
            vec!["Hello", " world", "'s", " ", "3", ".", "1", "4", "!!\n\n", "next", " ", " line", "  "]
        );
        assert_eq!(pretokenize("a\r\nb"), vec!["a", "\r\n", "b"]);
        assert_eq!(pretokenize("データは全部、チップ"), vec!["データは全部", "、チップ"]);
        assert_eq!(pretokenize("100円"), vec!["1", "0", "0", "円"]);
        assert_eq!(pretokenize(""), Vec::<&str>::new());
    }

    #[test]
    fn combining_marks_are_found() {
        assert!(has_combining("e\u{301}") && has_combining("か\u{3099}"));
        assert!(!has_combining("é が Größe 今日は"));
    }

    #[test]
    fn byte_map_is_gpt2() {
        let m = byte_chars();
        assert_eq!(m[b'!' as usize], '!');
        assert_eq!(m[b' ' as usize], 'Ġ');
        assert_eq!(m[b'\n' as usize], 'Ċ');
        assert_eq!(m[0x00], 'Ā'); // the bytes outside the kept ranges count up from U+0100
        assert_eq!(m[0xad], 'Ń'); // 33 control bytes, 34 of 0x7f..=0xa0, then 0xad
    }
}
