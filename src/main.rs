// Chatterbox-Nano in Rust: text -> speech tokens (T3) -> mel (S3Gen encoder +
// meanflow CFM) -> 24 kHz waveform (HiFT), plus the reference-clip front end.
// No Python, no GPU.
mod audio;
mod campplus;
mod cfm;
mod cli;
mod decoder;
mod fbank;
mod loudnorm;
mod ops;
mod prompt;
mod s3gen;
mod safet;
mod soxr;
mod st;
mod t3;
mod tok;
mod tokenizer;
mod ve;
mod vocoder;
mod w;

use anyhow::Result;
use candle_core::{Device, Tensor};
use std::io::Write;

const S3GEN_PATH: &str = "s3gen_meanflow.safetensors";

/// deterministic sampler: xorshift64*
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn normal_of(rng: &mut Rng) -> f32 {
    let u1 = rng.next_f32().max(1e-7);
    let u2 = rng.next_f32();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

fn read_f32(path: &str) -> Result<Vec<f32>> {
    let raw = std::fs::read(path)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_i64(path: &str) -> Result<Vec<i64>> {
    let raw = std::fs::read(path)?;
    Ok(raw
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

fn write_f32(path: &str, v: &[f32]) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    for x in v {
        f.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn write_i64(path: &str, v: &[i64]) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    for x in v {
        f.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn sample(
    logits: &mut [f32],
    generated: &[i64],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rep: f32,
    rng: &mut Rng,
) -> i64 {
    let v = logits.len();
    if temperature > 0.0 && temperature != 1.0 {
        for l in logits.iter_mut() {
            *l /= temperature;
        }
    }
    if top_k > 0 && top_k < v {
        let mut sorted: Vec<f32> = logits.to_vec();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let kth = sorted[top_k - 1];
        for l in logits.iter_mut() {
            if *l < kth {
                *l = f32::NEG_INFINITY;
            }
        }
    }
    if top_p < 1.0 {
        let mut idx: Vec<usize> = (0..v).filter(|&i| logits[i] > f32::NEG_INFINITY).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
        let max = logits[idx[0]];
        let mut probs: Vec<f32> = idx.iter().map(|&i| (logits[i] - max).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
        let mut cum = 0.0f32;
        let mut keep = Vec::new();
        for (n, &i) in idx.iter().enumerate() {
            keep.push(i);
            cum += probs[n];
            if cum >= top_p {
                break;
            }
        }
        let keepset: std::collections::HashSet<usize> = keep.into_iter().collect();
        for i in 0..v {
            if !keepset.contains(&i) {
                logits[i] = f32::NEG_INFINITY;
            }
        }
    }
    if rep != 1.0 {
        for &t in generated {
            let i = t as usize;
            if i < v {
                if logits[i] > 0.0 {
                    logits[i] /= rep;
                } else {
                    logits[i] *= rep;
                }
            }
        }
    }
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }
    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return i as i64;
        }
    }
    (v - 1) as i64
}

/// everything the two halves of the model need to speak in one voice
struct Conds {
    ve: Vec<f32>,    // 256-d voice-encoder embedding -> T3 speaker cond
    xv: Vec<f32>,    // 192-d campplus x-vector -> S3Gen spk_embed_affine
    t3_toks: Vec<i64>, // up to 375 tokens from the first 15 s -> T3 speech prompt
    s3_toks: Vec<i64>, // up to 250 tokens from the first 10 s -> S3Gen prompt token
    pfeat: Vec<f32>, // (frames, 80) S3Gen mel of the first 10 s
}

/// reference clip -> conds. 24 kHz loudness-normalised branch feeds the prompt
/// mel, the same audio resampled to 16 kHz feeds the voice encoder, the
/// x-vector and the speech tokenizer.
fn clip_conds(dir: &str, clip: &str, y16_in: Option<&str>, dump: Option<&str>) -> Result<Conds> {
    let (y, sr) = audio::read_wav(clip);
    let mut y24 = audio::resample(&y, sr, audio::S3GEN_SR);
    loudnorm::norm_loudness(&mut y24, audio::S3GEN_SR as f64, -27.0);
    if let Some(d) = dump {
        write_f32(&format!("{d}_y24.f32"), &y24)?;
    }
    let y16 = match y16_in {
        Some(p) => {
            let v = read_f32(p)?;
            eprintln!("y16: {} samples from {p} (fixed input)", v.len());
            v
        }
        None => {
            let own = audio::resample(&y24, audio::S3GEN_SR, audio::VE_SAMPLE_RATE);
            let sx = soxr::resample(&y24, audio::S3GEN_SR, audio::VE_SAMPLE_RATE);
            if let Some(d) = dump {
                write_f32(&format!("{d}_y16_own.f32"), &own)?;
                if let Some(v) = sx.as_ref() {
                    write_f32(&format!("{d}_y16_soxr.f32"), v)?;
                }
            }
            match sx {
                Some(v) => {
                    eprintln!("resampler: libsoxr ({} samples)", v.len());
                    v
                }
                None => {
                    eprintln!("resampler: built-in ({} samples)", own.len());
                    own
                }
            }
        }
    };

    // voice encoder: 1.6 s partials, mean, l2 norm
    let (trimmed, s, e) = audio::trim(&y16);
    let basis = audio::mel_basis(audio::VE_SAMPLE_RATE, 400, ve::N_MELS, 0.0, 8000.0);
    let (power, n_frames, n_bins) = audio::stft_power(&trimmed, 400, 160);
    let mel = audio::apply_mel(&power, n_frames, n_bins, &basis, ve::N_MELS);
    let (parts, n_wins, _, _) = ve::partials(&mel, n_frames);
    let vt = st::Tensors::load(&format!("{dir}/ve.safetensors"));
    let enc = ve::VoiceEncoder::load(&vt);
    let mut mean = vec![0f32; ve::EMB];
    for pi in 0..n_wins {
        let off = pi * ve::PARTIAL_FRAMES * ve::N_MELS;
        let emb = enc.embed_partial(&parts[off..off + ve::PARTIAL_FRAMES * ve::N_MELS]);
        for k in 0..ve::EMB {
            mean[k] += emb[k] / n_wins as f32;
        }
    }
    ve::l2norm(&mut mean);

    // campplus x-vector
    let (fb, frames) = fbank::fbank(&y16, audio::VE_SAMPLE_RATE as f64);
    let ct = st::Tensors::load(&format!("{dir}/speaker_encoder.safetensors"));
    let camp = campplus::CampPlus::new(&ct);
    let xv = camp.forward(&fb, frames, |_, _, _| {});

    // S3Gen prompt mel: first 10 s at 24 kHz
    let cut = y24.len().min(240000);
    let (pfeat, pf) = prompt::prompt_mel(&y24[..cut]);

    // speech tokens: first 15 s at 16 kHz (matches ENC_COND_LEN = 15 s)
    let n16 = ((15 * audio::VE_SAMPLE_RATE) as usize).min(y16.len());
    let w = w::Weights::load(&format!("{dir}/{S3GEN_PATH}"), &["tokenizer."], &Device::Cpu)?;
    let tk = tokenizer::Tok::load(&w)?;
    let all: Vec<i64> = tk.encode(&y16[..n16])?.iter().map(|&v| v as i64).collect();
    drop((w, tk));
    // T3 cond: 15 s cap; S3Gen prompt: mel_len must equal 2 * token_len
    let mut t3_toks = all.clone();
    t3_toks.truncate(375);
    let mut s3_toks = all;
    s3_toks.truncate(pf / 2);

    eprintln!(
        "conds: trim=({s},{e}) ve_windows={n_wins} xvector_frames={frames} prompt_feat={pf} t3_tokens={} s3_tokens={}",
        t3_toks.len(),
        s3_toks.len()
    );
    Ok(Conds { ve: mean, xv, t3_toks, s3_toks, pfeat })
}

/// the shipped built-in voice (conds.pt, dumped to f32/i64 files)
fn builtin_conds(dir: &str) -> Result<Conds> {
    Ok(Conds {
        ve: read_f32(&format!("{dir}/conds_speaker_emb.f32"))?,
        xv: read_f32(&format!("{dir}/conds_gen_embedding.f32"))?,
        t3_toks: read_i64(&format!("{dir}/conds_prompt_tokens.i64"))?,
        s3_toks: read_i64(&format!("{dir}/conds_gen_prompt_token.i64"))?,
        pfeat: read_f32(&format!("{dir}/conds_prompt_feat.f32"))?,
    })
}

/// text -> speech tokens with an already-loaded T3 and text tokenizer
fn gen_with(
    model: &t3::T3,
    tk: &tok::Tokenizer,
    conds: &Conds,
    text: &str,
    seed: u64,
    max_gen: usize,
) -> Result<Vec<i64>> {
    let ids = tk.encode(text);
    let text_ids: Vec<i64> = ids.iter().map(|&v| v as i64).collect();
    let spk = Tensor::from_slice(&conds.ve, (1, conds.ve.len()), &Device::Cpu)?;
    let spk = model.speaker_embed(&spk)?;
    let mut parts: Vec<Tensor> = vec![spk];
    parts.push(model.embed_speech(&conds.t3_toks)?);
    parts.push(model.embed_text(&text_ids)?);
    parts.push(model.embed_speech(&[6561])?);
    let mut x = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)?;
    let t = x.dim(0)?;
    x = x.add(&model.pos_emb(0, t)?)?;
    let mut caches = model.make_caches();
    let h = model.prefill(&x, &mut caches)?;
    let last = h.narrow(0, t - 1, 1)?;
    let mut logits = t3::f32_of(&model.speech_logits(&last)?)?;
    let mut rng = Rng(seed);
    let mut generated: Vec<i64> = vec![];
    let mut pos = t;
    let mut tok_id = sample(&mut logits, &generated, 0.8, 1000, 0.95, 1.2, &mut rng);
    generated.push(tok_id);
    while tok_id != 6562 && generated.len() < max_gen {
        let emb = model.embed_speech(&[tok_id])?;
        let emb = emb.add(&model.pos_emb(pos, 1)?)?;
        pos += 1;
        let h = model.step(&emb, &mut caches, pos - 1)?;
        let mut logits = t3::f32_of(&model.speech_logits(&h)?)?;
        tok_id = sample(&mut logits, &generated, 0.8, 1000, 0.95, 1.2, &mut rng);
        generated.push(tok_id);
    }
    if generated.last() == Some(&6562) {
        generated.pop();
    }
    Ok(generated)
}

/// text -> speech tokens, conditioned on `conds`
fn gen_tokens(dir: &str, conds: &Conds, text: &str, seed: u64, max_gen: usize) -> Result<Vec<i64>> {
    let model = t3::T3::load(&format!("{dir}/t3_nano_v1.safetensors"))?;
    let tk = tok::Tokenizer::load(dir)?;
    gen_with(&model, &tk, conds, text, seed, max_gen)
}

/// S3Gen half, loaded once and reused across lines.
struct Synth {
    enc: s3gen::Encoder,
    emb_w: Tensor,
    pw: Tensor,
    pb: Tensor,
    ew: Tensor,
    eb: Tensor,
    est: cfm::Estimator,
    hift: vocoder::Hift,
}

impl Synth {
    fn load(dir: &str) -> Result<Self> {
        let path = format!("{dir}/{S3GEN_PATH}");
        let ck = safet::Ckpt::open(&path)?;
        let enc = s3gen::Encoder::load(&ck)?;
        let emb_w = ck.t2("flow.input_embedding.weight", 6561, 512)?;
        let pw = ck.t2("flow.encoder_proj.weight", 80, 512)?;
        let pb = ck.t1("flow.encoder_proj.bias", 80)?;
        let ew = ck.t2("flow.spk_embed_affine_layer.weight", 80, 192)?;
        let eb = ck.t1("flow.spk_embed_affine_layer.bias", 80)?;
        drop(ck);
        let wf = w::Weights::load(&path, &["flow."], &Device::Cpu)?;
        let est = cfm::Estimator::load(&wf, "flow.decoder.estimator")?;
        drop(wf);
        let wv = w::Weights::load(&path, &["mel2wav."], &Device::Cpu)?;
        let hift = vocoder::Hift::load(&wv, "mel2wav")?;
        drop(wv);
        Ok(Self { enc, emb_w, pw, pb, ew, eb, est, hift })
    }

    /// speech tokens + conds -> 24 kHz samples
    fn run(&self, conds: &Conds, gen: &[i64], seed: u64, dump: Option<&str>) -> Result<Vec<f32>> {
        let mut toks = conds.s3_toks.clone();
        for &t in gen {
            if t < 6561 {
                toks.push(t);
            }
        }
        let mut rng = Rng(seed ^ 0x9E3779B97F4A7C15);
        toks.extend([4299i64, 4299, 4299]);
        let n_tok = toks.len();
        let mel_len = 2 * n_tok;
        eprintln!("tokens {n_tok} (prompt {}) -> mel {mel_len}", conds.s3_toks.len());

        let x = self.emb_w.index_select(&safet::ids_to_tensor(&toks)?, 0)?;
        let h = self.enc.forward(&x)?;
        let mu = h
            .matmul(&self.pw.t()?.contiguous()?)?
            .broadcast_add(&self.pb)?
            .transpose(0, 1)?
            .contiguous()?;
        let norm = conds.xv.iter().map(|v| v * v).sum::<f32>().sqrt();
        let en: Vec<f32> = conds.xv.iter().map(|v| v / norm).collect();
        let e = Tensor::from_slice(&en, (1, 192), &Device::Cpu)?;
        let spk80 = e
            .matmul(&self.ew.t()?.contiguous()?)?
            .broadcast_add(&self.eb)?
            .reshape((80,))?;
        let pm = conds.pfeat.len() / 80;
        let mut condv = vec![0f32; 80 * mel_len];
        for i in 0..pm.min(mel_len) {
            for j in 0..80 {
                condv[j * mel_len + i] = conds.pfeat[i * 80 + j];
            }
        }
        let cond = Tensor::from_slice(&condv, (80, mel_len), &Device::Cpu)?;
        let mut zv = vec![0f32; 80 * mel_len];
        for v in zv.iter_mut() {
            *v = normal_of(&mut rng);
        }
        let z0 = Tensor::from_slice(&zv, (80, mel_len), &Device::Cpu)?;
        if let Some(d) = dump {
            write_f32(&format!("{d}_z.f32"), &zv)?;
            write_i64(&format!("{d}_tokens.i64"), &toks)?;
            write_f32(&format!("{d}_mu.f32"), &t3::f32_of(&mu)?)?;
            write_f32(&format!("{d}_spk80.f32"), &t3::f32_of(&spk80)?)?;
            write_f32(&format!("{d}_cond.f32"), &condv)?;
        }
        let t0 = std::time::Instant::now();
        let (mel_full, _steps) = cfm::euler(&self.est, &z0, &mu, &spk80, &cond)?;
        let mel = mel_full.narrow(1, pm, mel_len - pm)?.contiguous()?;
        if let Some(d) = dump {
            write_f32(&format!("{d}_mel.f32"), &t3::f32_of(&mel)?)?;
        }
        eprintln!("cfm done {:.1}s, mel {:?}", t0.elapsed().as_secs_f32(), mel.dims());

        let frames = mel.dim(1)?;
        let l = frames * 480;
        let phase: Vec<f32> = (0..9).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let sine_noise: Vec<f32> = (0..9 * l).map(|_| normal_of(&mut rng)).collect();
        let nsf_noise: Vec<f32> = (0..l).map(|_| normal_of(&mut rng)).collect();
        let mut wav = self.hift.fwd(&mel, &phase, &sine_noise, &nsf_noise)?;
        eprintln!("vocoder done {:.1}s, {} samples", t0.elapsed().as_secs_f32(), wav.len());
        let n_trim = 24000 / 50;
        let mut fade = vec![0.0f32; 2 * n_trim];
        for i in 0..n_trim {
            let a = std::f64::consts::PI * (1.0 - i as f64 / (n_trim - 1) as f64);
            fade[n_trim + i] = ((a.cos() + 1.0) / 2.0) as f32;
        }
        for i in 0..(2 * n_trim).min(wav.len()) {
            wav[i] *= fade[i];
        }
        Ok(wav)
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut dir = "/tmp/models/nano".to_string();
    let mut text = String::from("Hello, this is Chatterbox Nano running in Rust.");
    let mut out = "/tmp/tokens".to_string();
    let mut seed = 1234u64;
    let mut max_gen = 1000usize;
    let mut stage: Option<String> = None;
    let mut wav: Option<String> = None;
    let mut clip: Option<String> = None;
    let mut script: Option<String> = None;
    let mut serve = false;
    let mut y16_in: Option<String> = None;
    let mut conds_in: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { dir = args[i + 1].clone(); i += 2; }
            "--text" => { text = args[i + 1].clone(); i += 2; }
            "--out" => { out = args[i + 1].clone(); i += 2; }
            "--seed" => { seed = args[i + 1].parse()?; i += 2; }
            "--max-tokens" => { max_gen = args[i + 1].parse()?; i += 2; }
            "--stage" => { stage = Some(args[i + 1].clone()); i += 2; }
            "--wav" => { wav = Some(args[i + 1].clone()); i += 2; }
            "--ref" => { clip = Some(args[i + 1].clone()); i += 2; }
            "--script" => { script = Some(args[i + 1].clone()); i += 2; }
            "--serve" => { serve = true; i += 1; }
            "--y16" => { y16_in = Some(args[i + 1].clone()); i += 2; }
            "--conds" => { conds_in = Some(args[i + 1].clone()); i += 2; }
            "--help" | "-h" => { print!("{}", cli::USAGE); return Ok(()); }
            other => { eprintln!("unknown arg {other}"); std::process::exit(2); }
        }
    }

    // ---------- serve: one model load, then a line per request on stdin.
    // Request:  <out prefix>\x1f<text>\n      Response: ok\t<wav>\t<samples>  |  err\t<message>
    // "bye" or EOF ends it. The film engine's provider keeps one of these alive per film, so a
    // twenty-line film pays for the models once; the CLI needs no daemon for its other modes.
    if serve {
        use std::io::BufRead;
        let conds = match clip.as_ref() {
            Some(c) => clip_conds(&dir, c, y16_in.as_deref(), None)?,
            None => builtin_conds(&dir)?,
        };
        let model = t3::T3::load(&format!("{dir}/t3_nano_v1.safetensors"))?;
        let tk = tok::Tokenizer::load(&dir)?;
        let syn = Synth::load(&dir)?;
        eprintln!("serve: ready");
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = match line {
                Ok(l) => l,
                Err(_) => break,
            };
            if line.trim() == "bye" {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            let (prefix, text) = match line.split_once('\u{1f}') {
                Some((p, t)) => (p.to_string(), t.to_string()),
                None => (line.clone(), String::new()),
            };
            let res = (|| -> Result<Vec<f32>> {
                let toks = gen_with(&model, &tk, &conds, &text, seed, max_gen)?;
                syn.run(&conds, &toks, seed, None)
            })();
            match res {
                Ok(wav) => {
                    let path = format!("{prefix}.wav");
                    match cli::write_wav(&path, &wav, 24000) {
                        Ok(()) => println!("ok\t{path}\t{}", wav.len()),
                        Err(e) => println!("err\t{e:#}"),
                    }
                }
                Err(e) => println!("err\t{e:#}"),
            }
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
        }
        return Ok(());
    }

    // ---------- batch: script -> takes/<id>.wav + narration.json
    if let Some(sp) = script.as_ref() {
        let lines = cli::parse_script(sp)?;
        let outdir = out.clone();
        std::fs::create_dir_all(format!("{outdir}/takes"))?;
        let conds = match clip.as_ref() {
            Some(c) => clip_conds(&dir, c, y16_in.as_deref(), None)?,
            None => builtin_conds(&dir)?,
        };
        let voice = match clip.as_ref() {
            Some(c) => c.clone(),
            None => "builtin conds.pt".to_string(),
        };
        let mut failed: Vec<(String, String, String)> = vec![];
        let mut toks: Vec<(String, String, Vec<i64>)> = vec![];
        {
            let model = t3::T3::load(&format!("{dir}/t3_nano_v1.safetensors"))?;
            let tk = tok::Tokenizer::load(&dir)?;
            for l in &lines {
                match gen_with(&model, &tk, &conds, &l.text, seed, max_gen) {
                    Ok(t) => toks.push((l.id.clone(), l.text.clone(), t)),
                    Err(e) => {
                        eprintln!("line {}: text stage failed: {e:#}", l.id);
                        failed.push((l.id.clone(), l.text.clone(), format!("{e:#}")));
                    }
                }
            }
        }
        let mut rows: Vec<cli::Row> = vec![];
        {
            let syn = Synth::load(&dir)?;
            for (id, text, t) in toks {
                match syn.run(&conds, &t, seed, None) {
                    Ok(wav) => {
                        let rel = format!("takes/{id}.wav");
                        let p = format!("{outdir}/{rel}");
                        cli::write_wav(&p, &wav, 24000)?;
                        rows.push(cli::Row {
                            id,
                            text,
                            wav: rel,
                            samples: wav.len(),
                            duration: wav.len() as f32 / 24000.0,
                            tokens: t.len(),
                        });
                    }
                    Err(e) => {
                        eprintln!("line {id}: audio stage failed: {e:#}");
                        failed.push((id, text, format!("{e:#}")));
                    }
                }
            }
        }
        let meta = cli::Meta {
            provider: "chatterbox-nano-rust".to_string(),
            model: format!("{dir}/t3_nano_v1.safetensors"),
            voice,
            seed,
        };
        cli::write_narration(&outdir, &meta, &rows, &failed)?;
        println!(
            "{} lines ok, {} failed -> {outdir}/narration.json",
            rows.len(),
            failed.len()
        );
        if !failed.is_empty() {
            std::process::exit(1);
        }
        return Ok(());
    }

    // ---------- reference clip -> conds (dumped, for parity checks)
    if stage.as_deref() == Some("conds") {
        let p = clip.or(wav).ok_or_else(|| anyhow::anyhow!("--ref required"))?;
        let c = clip_conds(&dir, &p, y16_in.as_deref(), Some(out.as_str()))?;
        write_f32(&format!("{out}_ve_embed.f32"), &c.ve)?;
        write_f32(&format!("{out}_xvector.f32"), &c.xv)?;
        write_f32(&format!("{out}_prompt_feat.f32"), &c.pfeat)?;
        write_i64(&format!("{out}_prompt_tokens.i64"), &c.t3_toks)?;
        write_i64(&format!("{out}_s3_tokens.i64"), &c.s3_toks)?;
        println!(
            "wrote {out}_{{ve_embed,xvector,prompt_feat,prompt_tokens}} ({} tokens, {} mel frames)",
            c.t3_toks.len(),
            c.pfeat.len() / 80
        );
        return Ok(());
    }

    // ---------- reference clip -> S3 speech tokens
    if stage.as_deref() == Some("tok") {
        let p = wav.or(clip).ok_or_else(|| anyhow::anyhow!("--wav required"))?;
        let (y, sr) = audio::read_wav(&p);
        let mut y24 = audio::resample(&y, sr, audio::S3GEN_SR);
        loudnorm::norm_loudness(&mut y24, audio::S3GEN_SR as f64, -27.0);
        let y16 = audio::resample(&y24, audio::S3GEN_SR, audio::VE_SAMPLE_RATE);
        write_f32(&format!("{out}_y16.f32"), &y16)?;
        let w = w::Weights::load(&format!("{dir}/{S3GEN_PATH}"), &["tokenizer."], &Device::Cpu)?;
        let tk = tokenizer::Tok::load(&w)?;
        let mel = tk.log_mel(&y16)?;
        std::fs::write(format!("{out}_mel.f32"), t3::f32_bytes(&mel)?)?;
        let t0 = std::time::Instant::now();
        let toks: Vec<i64> = tk.encode(&y16)?.iter().map(|&v| v as i64).collect();
        eprintln!("tokenizer: {} tokens in {:.1}s", toks.len(), t0.elapsed().as_secs_f32());
        write_i64(&format!("{out}_tokens.i64"), &toks)?;
        println!("wrote {out}_tokens.i64 ({} tokens)", toks.len());
        return Ok(());
    }

    // ---------- encoder only (for oracle comparison)
    if stage.as_deref() == Some("enc") {
        let ck = safet::Ckpt::open(&format!("{dir}/{S3GEN_PATH}"))?;
        let mut enc = s3gen::Encoder::load(&ck)?;
        enc.dump = Some(out.clone());
        let mut toks = read_i64(&format!("{dir}/conds_gen_prompt_token.i64"))?;
        for v in read_i64(&format!("{dir}/t3_speech_tokens.i64"))? {
            if v < 6561 {
                toks.push(v);
            }
        }
        if std::env::var("NOSIL").is_err() {
            toks.extend([4299i64, 4299, 4299]);
        }
        let emb_w = ck.t2("flow.input_embedding.weight", 6561, 512)?;
        let x = emb_w.index_select(&safet::ids_to_tensor(&toks)?, 0)?;
        let t0 = std::time::Instant::now();
        let h = enc.forward(&x)?;
        eprintln!("enc out {:?} in {:.2}s", h.dims(), t0.elapsed().as_secs_f32());
        let pw = ck.t2("flow.encoder_proj.weight", 80, 512)?;
        let pb = ck.t1("flow.encoder_proj.bias", 80)?;
        let proj = h.matmul(&pw.t()?.contiguous()?)?.broadcast_add(&pb)?;
        write_f32(&format!("{out}_enc.f32"), &t3::f32_of(&h)?)?;
        write_f32(&format!("{out}_proj.f32"), &t3::f32_of(&proj)?)?;
        println!("wrote {out}_enc.f32 and {out}_proj.f32");
        return Ok(());
    }

    // ---------- full chain: text -> wav (the default: a line in, a wav out)
    if stage.is_none() || stage.as_deref() == Some("wav") {
        // conds: a real clip if given, else the shipped built-in voice
        let conds = if let Some(pfx) = conds_in.as_ref() {
            Conds {
                ve: read_f32(&format!("{pfx}_ve_embed.f32"))?,
                xv: read_f32(&format!("{pfx}_xvector.f32"))?,
                t3_toks: read_i64(&format!("{pfx}_prompt_tokens.i64"))?,
                s3_toks: read_i64(&format!("{pfx}_s3_tokens.i64"))?,
                pfeat: read_f32(&format!("{pfx}_prompt_feat.f32"))?,
            }
        } else if let Some(c) = clip.as_ref() {
            clip_conds(&dir, c, y16_in.as_deref(), None)?
        } else {
            let pf = read_f32(&format!("{dir}/conds_prompt_feat.f32"))?;
            Conds {
                ve: read_f32(&format!("{dir}/conds_speaker_emb.f32"))?,
                xv: read_f32(&format!("{dir}/conds_gen_embedding.f32"))?,
                t3_toks: read_i64(&format!("{dir}/conds_prompt_tokens.i64"))?,
                s3_toks: read_i64(&format!("{dir}/conds_gen_prompt_token.i64"))?,
                pfeat: pf,
            }
        };
        let gen = if let Some(p) = wav.as_ref() {
            read_i64(p)?
        } else {
            gen_tokens(&dir, &conds, &text, seed, max_gen)?
        };
        let dump = if std::env::var("DUMP").is_ok() { Some(out.as_str()) } else { None };
        let syn = Synth::load(&dir)?;
        let mut wav_out = syn.run(&conds, &gen, seed, dump)?;
        let outwav = format!("{out}.wav");
        write_i64(&format!("{out}_gen.i64"), &gen)?;
        cli::write_wav(&outwav, &wav_out, 24000)?;
        println!(
            "wrote {outwav} ({:.2}s audio, {} tokens)",
            wav_out.len() as f32 / 24000.0,
            gen.len()
        );
        wav_out.clear();
        return Ok(());
    }

    // ---------- tokens only (parity work)
    if stage.as_deref() != Some("t3") {
        eprintln!("unknown --stage; see --help");
        std::process::exit(2);
    }
    let conds = Conds {
        ve: read_f32(&format!("{dir}/conds_speaker_emb.f32"))?,
        xv: read_f32(&format!("{dir}/conds_gen_embedding.f32"))?,
        t3_toks: read_i64(&format!("{dir}/conds_prompt_tokens.i64"))?,
        s3_toks: read_i64(&format!("{dir}/conds_gen_prompt_token.i64"))?,
        pfeat: vec![],
    };
    let toks = gen_tokens(&dir, &conds, &text, seed, max_gen)?;
    write_i64(&format!("{dir}/t3_speech_tokens.i64"), &toks)?;
    let mut ft = std::fs::File::create(format!("{out}.txt"))?;
    for t in &toks {
        writeln!(ft, "{t}")?;
    }
    println!("{}", toks.len());
    Ok(())
}
