//! Audio front end: wav decode, resample, trim, mel, STFT.
const VE_SR: u32 = 16000;
pub const S3GEN_SR: u32 = 24000;

pub fn read_wav(path: &str) -> (Vec<f32>, u32) {
    let b = std::fs::read(path).expect("read wav");
    assert_eq!(&b[0..4], b"RIFF", "not a RIFF file");
    assert_eq!(&b[8..12], b"WAVE", "not a WAVE file");
    let mut pos = 12usize;
    let (mut fmt_tag, mut channels, mut sr, mut bits) = (1u16, 1u16, 16000u32, 16u16);
    let mut data: Option<(usize, usize)> = None;
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let sz = u32::from_le_bytes([b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]]) as usize;
        let body = pos + 8;
        if id == b"fmt " {
            fmt_tag = u16::from_le_bytes([b[body], b[body + 1]]);
            channels = u16::from_le_bytes([b[body + 2], b[body + 3]]);
            sr = u32::from_le_bytes([b[body + 4], b[body + 5], b[body + 6], b[body + 7]]);
            bits = u16::from_le_bytes([b[body + 14], b[body + 15]]);
        } else if id == b"data" {
            data = Some((body, sz.min(b.len() - body)));
        }
        pos = body + sz + (sz & 1);
    }
    let (off, len) = data.expect("no data chunk");
    let bytes_per = (bits / 8) as usize;
    let ch = channels as usize;
    let n_frames = len / (bytes_per * ch);
    let mut out = vec![0f32; n_frames];
    for i in 0..n_frames {
        let mut acc = 0f64;
        for c in 0..ch {
            let p = off + (i * ch + c) * bytes_per;
            let v = match (fmt_tag, bits) {
                (3, 32) => f32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as f64,
                (_, 16) => i16::from_le_bytes([b[p], b[p + 1]]) as f64 / 32768.0,
                (_, 24) => {
                    let v = (((b[p + 2] as i32) << 24) | ((b[p + 1] as i32) << 16) | ((b[p] as i32) << 8)) >> 8;
                    v as f64 / 8388608.0
                }
                (_, 32) => i32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as f64 / 2147483648.0,
                other => panic!("unsupported wav format {:?}", other),
            };
            acc += v;
        }
        out[i] = (acc / ch as f64) as f32;
    }
    (out, sr)
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let q = x * x / 4.0;
    for k in 1..50 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < 1e-18 * sum { break; }
    }
    sum
}

pub fn resample(x: &[f32], sr_in: u32, sr_out: u32) -> Vec<f32> {
    if sr_in == sr_out { return x.to_vec(); }
    let ratio = sr_out as f64 / sr_in as f64;
    let fc = 0.5 * ratio.min(1.0) * 0.96;
    let half = (32.0 / (2.0 * fc)).ceil() as i64;
    let beta = 8.6;
    let i0b = bessel_i0(beta);
    let n_out = (x.len() as f64 * ratio).floor() as usize;
    let mut out = vec![0f32; n_out];
    for n in 0..n_out {
        let t = n as f64 / ratio;
        let i0 = t.floor() as i64;
        let mut acc = 0f64;
        let mut wsum = 0f64;
        for k in (-half + 1)..=half {
            let idx = i0 + k;
            if idx < 0 || idx as usize >= x.len() { continue; }
            let d = t - idx as f64;
            let arg = d / half as f64;
            let win = if arg.abs() >= 1.0 { 0.0 } else { bessel_i0(beta * (1.0 - arg * arg).sqrt()) / i0b };
            let sinc = if d.abs() < 1e-12 { 1.0 } else { let a = 2.0 * std::f64::consts::PI * fc * d; a.sin() / a };
            let h = 2.0 * fc * sinc * win;
            acc += h * x[idx as usize] as f64;
            wsum += h;
        }
        out[n] = if wsum.abs() > 1e-9 { (acc / wsum) as f32 } else { acc as f32 };
    }
    out
}

/// librosa.effects.trim(y, top_db=20) with frame_length 2048, hop 512, ref=max
pub fn trim(y: &[f32]) -> (Vec<f32>, usize, usize) {
    let (frame_length, hop_length) = (2048usize, 512usize);
    let pad = frame_length / 2;
    let n_frames = 1 + y.len() / hop_length;
    let mut db = vec![0f32; n_frames];
    let amin = 1e-5f32;
    for f in 0..n_frames {
        let start = f as i64 * hop_length as i64 - pad as i64;
        let mut acc = 0f64;
        for i in 0..frame_length {
            let p = start + i as i64;
            let v = if p < 0 || p as usize >= y.len() { 0.0 } else { y[p as usize] as f64 };
            acc += v * v;
        }
        let rms = (acc / frame_length as f64).sqrt() as f32;
        db[f] = 20.0 * rms.max(amin).log10();
    }
    let refdb = db.iter().cloned().fold(f32::MIN, f32::max);
    let thr = refdb - 20.0;
    let (mut first, mut last) = (None, None);
    for (i, d) in db.iter().enumerate() {
        if *d > thr {
            if first.is_none() { first = Some(i); }
            last = Some(i);
        }
    }
    let (start, end) = match (first, last) {
        (Some(a), Some(b)) => (a * hop_length, ((b + 1) * hop_length).min(y.len())),
        _ => (0, 0),
    };
    (y[start..end].to_vec(), start, end)
}

fn hz_to_mel(f: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if f < min_log_hz { f / f_sp } else { min_log_mel + (f / min_log_hz).ln() / logstep }
}
fn mel_to_hz(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if m < min_log_mel { m * f_sp } else { min_log_hz * ((m - min_log_mel) * logstep).exp() }
}

pub fn mel_basis(sr: u32, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<f32> {
    let (m0, m1) = (hz_to_mel(fmin), hz_to_mel(fmax));
    let mel_f: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(m0 + (m1 - m0) * i as f64 / (n_mels + 1) as f64)).collect();
    let n_bins = 1 + n_fft / 2;
    let freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * sr as f64 / n_fft as f64).collect();
    let mut w = vec![0f32; n_mels * n_bins];
    for i in 0..n_mels {
        let fdiff0 = mel_f[i + 1] - mel_f[i];
        let fdiff1 = mel_f[i + 2] - mel_f[i + 1];
        let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
        for k in 0..n_bins {
            let lower = (freqs[k] - mel_f[i]) / fdiff0;
            let upper = (mel_f[i + 2] - freqs[k]) / fdiff1;
            w[i * n_bins + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32).collect()
}

/// Power spectrogram: librosa.stft(center=True, pad_mode="reflect"), mel_power=2.0
pub fn stft_power(y: &[f32], n_fft: usize, hop: usize) -> (Vec<f32>, usize, usize) {
    let pad = n_fft / 2;
    let n = y.len();
    let n_frames = 1 + n / hop;
    let n_bins = 1 + n_fft / 2;
    let win = hann(n_fft);
    let mut cos_t = vec![0f32; n_bins * n_fft];
    let mut sin_t = vec![0f32; n_bins * n_fft];
    for k in 0..n_bins {
        for i in 0..n_fft {
            let a = -2.0 * std::f64::consts::PI * (k as f64) * (i as f64) / n_fft as f64;
            cos_t[k * n_fft + i] = a.cos() as f32;
            sin_t[k * n_fft + i] = a.sin() as f32;
        }
    }
    let mut out = vec![0f32; n_frames * n_bins];
    let mut buf = vec![0f32; n_fft];
    for f in 0..n_frames {
        let start = f as i64 * hop as i64 - pad as i64;
        for i in 0..n_fft {
            let p = start + i as i64;
            let v = if p < 0 {
                y[(-p) as usize]
            } else if p as usize >= n {
                let j = 2 * (n as i64 - 1) - p;
                if j >= 0 && (j as usize) < n { y[j as usize] } else { 0.0 }
            } else { y[p as usize] };
            buf[i] = v * win[i];
        }
        for k in 0..n_bins {
            let (mut re, mut im) = (0f32, 0f32);
            let ct = &cos_t[k * n_fft..(k + 1) * n_fft];
            let st = &sin_t[k * n_fft..(k + 1) * n_fft];
            for i in 0..n_fft {
                re += buf[i] * ct[i];
                im += buf[i] * st[i];
            }
            out[f * n_bins + k] = re * re + im * im;
        }
    }
    (out, n_frames, n_bins)
}

pub fn apply_mel(power: &[f32], n_frames: usize, n_bins: usize, basis: &[f32], n_mels: usize) -> Vec<f32> {
    let mut mel = vec![0f32; n_frames * n_mels];
    for f in 0..n_frames {
        for m in 0..n_mels {
            let b = &basis[m * n_bins..(m + 1) * n_bins];
            let p = &power[f * n_bins..(f + 1) * n_bins];
            let mut acc = 0f32;
            for k in 0..n_bins { acc += b[k] * p[k]; }
            mel[f * n_mels + m] = acc;
        }
    }
    mel
}

pub const VE_SAMPLE_RATE: u32 = VE_SR;
