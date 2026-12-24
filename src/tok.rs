// GPT-2 byte-level BPE, matching the tokenizer that ships with the Nano
// checkpoint (vocab.json + merges.txt + the 19 paralinguistic tags).
// Implemented directly from the vocabulary files: no tokenizer crate.
use anyhow::{anyhow, Result};
use std::collections::HashMap;

fn bytes_to_unicode() -> Vec<char> {
    let mut bs: Vec<u32> = (33u32..=126).chain(161u32..=172).chain(174u32..=255).collect();
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    // table indexed by byte value, not by position in the list
    let mut table = vec![' '; 256];
    for (i, &b) in bs.iter().enumerate() {
        table[b as usize] = char::from_u32(cs[i]).unwrap();
    }
    table
}

pub struct Tokenizer {
    enc: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    byte_map: Vec<char>,
    unk: u32,
}

impl Tokenizer {
    pub fn load(dir: &str) -> Result<Self> {
        let vocab: HashMap<String, u32> =
            serde_json_lite::parse_object(&std::fs::read_to_string(format!("{dir}/vocab.json"))?)?;
        let merges_txt = std::fs::read_to_string(format!("{dir}/merges.txt"))?;
        let mut ranks = HashMap::new();
        for (i, line) in merges_txt.lines().enumerate() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut it = line.splitn(2, ' ');
            if let (Some(a), Some(b)) = (it.next(), it.next()) {
                ranks.insert((a.to_string(), b.to_string()), i);
            }
        }
        // paralinguistic tags and <|endoftext|> live in added_tokens.json
        let mut enc = vocab;
        if let Ok(s) = std::fs::read_to_string(format!("{dir}/added_tokens.json")) {
            let extra: HashMap<String, u32> = serde_json_lite::parse_object(&s)?;
            for (k, v) in extra {
                enc.insert(k, v);
            }
        }
        let unk = *enc.get("<|endoftext|>").unwrap_or(&50256);
        Ok(Self { enc, ranks, byte_map: bytes_to_unicode(), unk })
    }

    pub fn debug(&self) {
        eprintln!("vocab {} merges {} H={:?} Hello={:?} bang={:?} gH={:?} gt={:?}", self.enc.len(), self.ranks.len(), self.enc.get("H"), self.enc.get("Hello"), self.enc.get("!"), self.enc.get("ĠH"), self.enc.get("Ġt"));
    }

    fn bpe(&self, word: &str) -> Vec<u32> {
        let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if syms.is_empty() {
            return vec![];
        }
        loop {
            let mut best: Option<(usize, usize)> = None; // (rank, position)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map(|(br, _)| r < br).unwrap_or(true) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, pos)) = best else { break };
            let merged = format!("{}{}", syms[pos], syms[pos + 1]);
            syms.splice(pos..pos + 2, [merged]);
        }
        syms.iter()
            .map(|s| *self.enc.get(s).unwrap_or(&self.unk))
            .collect()
    }

    /// Byte-level encode of one pre-split word.
    fn word(&self, w: &str) -> Vec<u32> {
        let mut mapped = String::new();
        for b in w.as_bytes() {
            mapped.push(self.byte_map[*b as usize]);
        }
        let ids = self.bpe(&mapped);
        eprintln!("word {:?} mapped {:?} ids {:?}", w, mapped, ids);
        ids
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        // Word splitter equivalent to the GPT-2 pattern for ordinary prose:
        // an optional leading space sticks to the following word; letters,
        // digits and other symbols are grouped separately; runs of whitespace
        // stay together.
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            let start = i;
            let mut cur = String::new();
            if chars[i] == ' ' && i + 1 < chars.len() && !chars[i + 1].is_whitespace() {
                cur.push(' ');
                i += 1;
            }
            if i < chars.len() {
                let c = chars[i];
                if c.is_alphabetic() {
                    while i < chars.len() && chars[i].is_alphabetic() {
                        cur.push(chars[i]);
                        i += 1;
                    }
                } else if c.is_numeric() {
                    while i < chars.len() && chars[i].is_numeric() {
                        cur.push(chars[i]);
                        i += 1;
                    }
                } else if c.is_whitespace() {
                    while i < chars.len() && chars[i].is_whitespace() {
                        cur.push(chars[i]);
                        i += 1;
                    }
                } else {
                    while i < chars.len()
                        && !chars[i].is_alphanumeric()
                        && !chars[i].is_whitespace()
                    {
                        cur.push(chars[i]);
                        i += 1;
                    }
                }
            }
            if i == start {
                i += 1;
            }
            if !cur.is_empty() {
                out.extend(self.word(&cur));
            }
        }
        out
    }
}

/// Tiny JSON object parser ({"str": int, ...}) so the tokenizer needs no serde.
mod serde_json_lite {
    use anyhow::{anyhow, Result};
    use std::collections::HashMap;

    pub fn parse_object(s: &str) -> Result<HashMap<String, u32>> {
        let b: Vec<char> = s.chars().collect();
        let mut i = 0usize;
        let mut out = HashMap::new();
        let skip_ws = |i: &mut usize| {
            while *i < b.len() && b[*i].is_whitespace() {
                *i += 1;
            }
        };
        skip_ws(&mut i);
        if b.get(i) != Some(&'{') {
            return Err(anyhow!("expected object"));
        }
        i += 1;
        loop {
            skip_ws(&mut i);
            match b.get(i) {
                Some('}') => break,
                Some(',') => {
                    i += 1;
                    continue;
                }
                Some('"') => {
                    i += 1;
                    let mut key = String::new();
                    while i < b.len() && b[i] != '"' {
                        if b[i] == '\\' {
                            i += 1;
                            match b.get(i) {
                                Some('n') => key.push('\n'),
                                Some('t') => key.push('\t'),
                                Some('r') => key.push('\r'),
                                Some('u') => {
                                    let hex: String = b[i + 1..(i + 5).min(b.len())].iter().collect();
                                    if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                                        if let Some(c) = char::from_u32(cp) {
                                            key.push(c);
                                        }
                                    }
                                    i += 4;
                                }
                                Some(c) => key.push(*c),
                                None => break,
                            }
                            i += 1;
                        } else {
                            key.push(b[i]);
                            i += 1;
                        }
                    }
                    i += 1; // closing quote
                    skip_ws(&mut i);
                    if b.get(i) != Some(&':') {
                        return Err(anyhow!("expected colon"));
                    }
                    i += 1;
                    skip_ws(&mut i);
                    let st = i;
                    while i < b.len() && (b[i].is_ascii_digit() || b[i] == '-') {
                        i += 1;
                    }
                    let num: String = b[st..i].iter().collect();
                    if let Ok(v) = num.parse::<u32>() {
                        out.insert(key, v);
                    }
                }
                Some(_) => i += 1,
                None => break,
            }
        }
        Ok(out)
    }
}
