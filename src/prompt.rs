//! s3gen prompt features: mel_spectrogram() from s3gen/utils/mel.py on the 24 kHz reference clip,
//! cut to 10 s. n_fft 1920, hop 480, reflect pad 720 each side, hann, magnitude sqrt(pow2 + 1e-9),
//! librosa slaney mel (80 bins, fmax 8000), log with a 1e-5 clamp.
use crate::audio;

pub const SR: u32 = 24000;
const N_FFT: usize = 1920;
const HOP: usize = 480;
const N_MELS: usize = 80;
const CLAMP: f32 = 1e-5;

pub fn prompt_mel(y24: &[f32]) -> (Vec<f32>, usize) {
    let pad = (N_FFT - HOP) / 2;
    let n = y24.len();
    let mut padded = Vec::with_capacity(n + 2 * pad);
    for i in 0..pad {
        padded.push(y24[pad - i]);
    }
    padded.extend_from_slice(y24);
    for k in 0..pad {
        padded.push(y24[n - 2 - k]);
    }
    let frames = 1 + (padded.len() - N_FFT) / HOP;
    let n_bins = N_FFT / 2 + 1;
    let win: Vec<f32> = (0..N_FFT)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()) as f32)
        .collect();
    let basis = audio::mel_basis(SR, N_FFT, N_MELS, 0.0, 8000.0);
    let mut cos_t = vec![0f32; n_bins * N_FFT];
    let mut sin_t = vec![0f32; n_bins * N_FFT];
    for k in 0..n_bins {
        for i in 0..N_FFT {
            let a = -2.0 * std::f64::consts::PI * (k as f64) * (i as f64) / N_FFT as f64;
            cos_t[k * N_FFT + i] = a.cos() as f32;
            sin_t[k * N_FFT + i] = a.sin() as f32;
        }
    }
    let mut out = vec![0f32; frames * N_MELS];
    let mut buf = vec![0f32; N_FFT];
    let mut mag = vec![0f32; n_bins];
    for f in 0..frames {
        let off = f * HOP;
        for i in 0..N_FFT {
            buf[i] = padded[off + i] * win[i];
        }
        for k in 0..n_bins {
            let ct = &cos_t[k * N_FFT..(k + 1) * N_FFT];
            let st = &sin_t[k * N_FFT..(k + 1) * N_FFT];
            let (mut re, mut im) = (0f32, 0f32);
            for i in 0..N_FFT {
                re += buf[i] * ct[i];
                im += buf[i] * st[i];
            }
            mag[k] = (re * re + im * im + 1e-9).sqrt();
        }
        for m in 0..N_MELS {
            let row = &basis[m * n_bins..(m + 1) * n_bins];
            let mut acc = 0f32;
            for k in 0..n_bins {
                acc += row[k] * mag[k];
            }
            out[f * N_MELS + m] = acc.max(CLAMP).ln();
        }
    }
    (out, frames)
}
