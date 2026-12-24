//! Kaldi-compatible 80-bin filterbank, as torchaudio.compliance.kaldi.fbank(audio, num_mel_bins=80)
//! with its defaults: 25 ms / 10 ms, povey window, preemphasis 0.97, DC removal, 512-pt FFT,
//! power spectrum, natural log with float32 epsilon floor, snip_edges.

pub const NUM_MELS: usize = 80;
pub const FFT_SIZE: usize = 512;
pub const WIN: usize = 400;
pub const SHIFT: usize = 160;
const EPS: f32 = 1.1920929e-07; // torch.finfo(torch.float32).eps

fn mel_scale(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

pub fn mel_banks(num_bins: usize, fft_size: usize, sr: f64, low: f64, high: f64) -> Vec<f32> {
    let nyquist = 0.5 * sr;
    let hi = if high <= 0.0 { high + nyquist } else { high };
    let num_fft_bins = fft_size / 2;
    let fft_bin_width = sr / fft_size as f64;
    let mel_low = mel_scale(low);
    let mel_high = mel_scale(hi);
    let delta = (mel_high - mel_low) / (num_bins + 1) as f64;
    let mut out = vec![0f32; num_bins * num_fft_bins];
    for i in 0..num_bins {
        let left = mel_low + i as f64 * delta;
        let center = mel_low + (i + 1) as f64 * delta;
        let right = mel_low + (i + 2) as f64 * delta;
        for k in 0..num_fft_bins {
            let mel = mel_scale(k as f64 * fft_bin_width);
            let up = (mel - left) / (center - left);
            let down = (right - mel) / (right - center);
            out[i * num_fft_bins + k] = up.min(down).max(0.0) as f32;
        }
    }
    out
}

fn povey(n: usize) -> Vec<f32> {
    let mut w = vec![0f32; n];
    for i in 0..n {
        let v = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n as f64 - 1.0)).cos();
        w[i] = (v as f32).powf(0.85);
    }
    w
}

/// (T, 80) log-mel filterbank with the per-bin mean subtracted over time.
pub fn fbank(y: &[f32], sr: f64) -> (Vec<f32>, usize) {
    let n = y.len();
    assert!(n >= WIN, "clip shorter than one 25 ms frame");
    let m = 1 + (n - WIN) / SHIFT;
    let banks = mel_banks(NUM_MELS, FFT_SIZE, sr, 20.0, 0.0);
    let win = povey(WIN);
    let n_bins = FFT_SIZE / 2 + 1;
    let mut cos_t = vec![0f32; n_bins * FFT_SIZE];
    let mut sin_t = vec![0f32; n_bins * FFT_SIZE];
    for k in 0..n_bins {
        for i in 0..FFT_SIZE {
            let a = -2.0 * std::f64::consts::PI * (k as f64) * (i as f64) / FFT_SIZE as f64;
            cos_t[k * FFT_SIZE + i] = a.cos() as f32;
            sin_t[k * FFT_SIZE + i] = a.sin() as f32;
        }
    }
    let mut out = vec![0f32; m * NUM_MELS];
    let mut buf = vec![0f32; FFT_SIZE];
    let mut frame = vec![0f32; WIN];
    let mut power = vec![0f32; FFT_SIZE / 2]; // bins 0..255 feed the filterbank
    for t in 0..m {
        let off = t * SHIFT;
        frame.copy_from_slice(&y[off..off + WIN]);
        let mean: f32 = frame.iter().sum::<f32>() / WIN as f32;
        for v in frame.iter_mut() {
            *v -= mean;
        }
        // preemphasis, first sample replicates
        let mut prev = frame[0];
        for v in frame.iter_mut() {
            let cur = *v;
            *v = cur - 0.97 * prev;
            prev = cur;
        }
        for i in 0..WIN {
            buf[i] = frame[i] * win[i];
        }
        for i in WIN..FFT_SIZE {
            buf[i] = 0.0;
        }
        for k in 0..FFT_SIZE / 2 {
            let ct = &cos_t[k * FFT_SIZE..(k + 1) * FFT_SIZE];
            let st = &sin_t[k * FFT_SIZE..(k + 1) * FFT_SIZE];
            let (mut re, mut im) = (0f32, 0f32);
            for i in 0..FFT_SIZE {
                re += buf[i] * ct[i];
                im += buf[i] * st[i];
            }
            power[k] = re * re + im * im;
        }
        for b in 0..NUM_MELS {
            let row = &banks[b * (FFT_SIZE / 2)..(b + 1) * (FFT_SIZE / 2)];
            let mut acc = 0f32;
            for k in 0..FFT_SIZE / 2 {
                acc += row[k] * power[k];
            }
            out[t * NUM_MELS + b] = acc.max(EPS).ln();
        }
    }
    // subtract the mean of each bin over time
    for b in 0..NUM_MELS {
        let mut s = 0f32;
        for t in 0..m {
            s += out[t * NUM_MELS + b];
        }
        let mu = s / m as f32;
        for t in 0..m {
            out[t * NUM_MELS + b] -= mu;
        }
    }
    (out, m)
}
