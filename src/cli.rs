// Batch CLI in the engine's handoff shape: one wav per line of the script.
//   takes/<line id>.wav   24 kHz mono PCM_16
//   narration.json        per line: id, text, wav, samples, duration
use anyhow::{anyhow, Result};
use std::io::Write;
use std::path::Path;

pub const USAGE: &str = "\
cbtts - Chatterbox Nano text-to-speech, native Rust (candle), CPU only.

USAGE
  cbtts --script SCRIPT --out DIR [--ref CLIP.wav] [--seed N] [--model DIR]
        cbtts --text \"LINE\" --out PREFIX [--ref CLIP.wav] [--seed N]
        cbtts --help

  --script FILE   one line per wav. Either \"id<TAB>text\" or plain lines that
                  get ids line_0001, line_0002, ...  '#' starts a comment.
  --out DIR       batch: writes DIR/takes/<id>.wav and DIR/narration.json.
                  single line: writes <PREFIX>.wav.
  --ref CLIP.wav  voice to clone (10-15 s of clean speech). Omit for the
                  built-in voice shipped with the model.
  --seed N        sampler seed, default 1234.
  --model DIR     directory holding t3_nano_v1.safetensors, s3gen_meanflow,
                  ve.safetensors, speaker_encoder.safetensors and the conds.
  --stage S       debug stages: conds | tok | enc | wav.

OUTPUT
  24 kHz mono PCM_16, one file per line, named after the line id. narration.json
  carries each line's id, text, wav path, sample count and duration so the
  engine can lay takes against its beats.

DETERMINISM
  Per run, not across versions. The same seed reproduces the same audio from the
  same build on the same model files. Token sampling is not reproducible across
  builds or toolchain versions: a rebuild may sample a different take from the
  same seed, and a different take is not a bug. Speech tokens, mel and wav are
  not cross-version parity targets.

FAILURES
  A line that fails is recorded under \"failed\" in narration.json and the run
  continues. The process exits 1 if any line failed, 0 if all succeeded.
";

/// 16-bit PCM mono wav writer (24 kHz for this model).
pub fn write_wav(path: &str, samples: &[f32], sr: u32) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    let data_len = (samples.len() * 2) as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?; // chunk size
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&sr.to_le_bytes())?;
    f.write_all(&(sr * 2).to_le_bytes())?; // byte rate
    f.write_all(&2u16.to_le_bytes())?; // block align
    f.write_all(&16u16.to_le_bytes())?; // bits
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

pub struct Line {
    pub id: String,
    pub text: String,
}

pub struct Row {
    pub id: String,
    pub text: String,
    pub wav: String,
    pub samples: usize,
    pub duration: f32,
    pub tokens: usize,
}

pub struct Meta {
    pub provider: String,
    pub model: String,
    pub voice: String,
    pub seed: u64,
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\t', " ")
        .replace('\n', " ")
        .replace('\r', " ")
}

/// Parse a script file: either "id<TAB>text" per line, or plain lines that get
/// ids line_0001, line_0002, ...
pub fn parse_script(path: &str) -> Result<Vec<Line>> {
    let raw = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line.split_once('\t') {
            Some((id, text)) if !id.trim().is_empty() => out.push(Line {
                id: id.trim().to_string(),
                text: text.trim().to_string(),
            }),
            _ => out.push(Line {
                id: format!("line_{:04}", i + 1),
                text: line.to_string(),
            }),
        }
    }
    if out.is_empty() {
        return Err(anyhow!("script {path} has no lines"));
    }
    Ok(out)
}

/// Write the engine's handoff: narration.json in the shape the film engine
/// reads (provider "files" + voice.dir "takes" means: takes/<id>.wav exists),
/// plus cbtts_report.json with the diagnostics the engine does not need.
pub fn write_narration(
    dir: &str,
    meta: &Meta,
    rows: &[Row],
    failed: &[(String, String, String)],
) -> Result<()> {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str("  \"fps\": 24,\n");
    s.push_str("  \"provider\": \"files\",\n");
    s.push_str("  \"voice\": {\"dir\": \"takes\"},\n");
    s.push_str("  \"pause\": 0.35,\n");
    s.push_str("  \"lines\": [\n");
    for (i, r) in rows.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"id\": \"{}\", \"text\": \"{}\"}}{}\n",
            esc(&r.id),
            esc(&r.text),
            if i + 1 < rows.len() { "," } else { "" }
        ));
    }
    s.push_str("  ]\n}\n");
    std::fs::write(Path::new(dir).join("narration.json"), s)?;

    let mut r = String::new();
    r.push_str("{\n");
    r.push_str(&format!("  \"provider\": \"{}\",\n", esc(&meta.provider)));
    r.push_str("  \"sample_rate\": 24000,\n");
    r.push_str("  \"format\": \"pcm_s16le\",\n");
    r.push_str("  \"channels\": 1,\n");
    r.push_str(&format!("  \"model\": \"{}\",\n", esc(&meta.model)));
    r.push_str(&format!("  \"voice\": \"{}\",\n", esc(&meta.voice)));
    r.push_str(&format!("  \"seed\": {},\n", meta.seed));
    r.push_str(
        "  \"determinism\": \"per-run only; the same seed reproduces this build, not another\",\n",
    );
    r.push_str(&format!("  \"lines_ok\": {},\n", rows.len()));
    r.push_str(&format!("  \"lines_failed\": {},\n", failed.len()));
    r.push_str("  \"takes\": [\n");
    for (i, row) in rows.iter().enumerate() {
        r.push_str(&format!(
            "    {{\"id\": \"{}\", \"wav\": \"{}\", \"samples\": {}, \"duration\": {:.3}, \"tokens\": {}}}{}\n",
            esc(&row.id),
            esc(&row.wav),
            row.samples,
            row.duration,
            row.tokens,
            if i + 1 < rows.len() { "," } else { "" }
        ));
    }
    r.push_str("  ],\n");
    r.push_str("  \"failed\": [\n");
    for (i, (id, text, err)) in failed.iter().enumerate() {
        r.push_str(&format!(
            "    {{\"id\": \"{}\", \"text\": \"{}\", \"error\": \"{}\"}}{}\n",
            esc(id),
            esc(text),
            esc(err),
            if i + 1 < failed.len() { "," } else { "" }
        ));
    }
    r.push_str("  ]\n}\n");
    std::fs::write(Path::new(dir).join("cbtts_report.json"), r)?;
    Ok(())
}
