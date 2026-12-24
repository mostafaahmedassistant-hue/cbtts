// S3 speech tokenizer (speech_tokenizer_v2_25hz): 16 kHz audio -> 25 Hz tokens.
// Conformer-ish encoder (2 strided convs, 6 FSMN-attention blocks with rotary)
// then an FSQ head (project to 8 dims, tanh, round, base-3 digits).
use crate::ops::{gelu, Conv, LayerNorm, Lin};
use crate::w::Weights;
use anyhow::Result;
use candle_core::{Device, Tensor, D};

const N_STATE: usize = 1280;
const N_HEAD: usize = 20;
const HD: usize = 64;
const N_MELS: usize = 128;
const N_FFT: usize = 400;
const HOP: usize = 160;

pub struct Tok {
    mel_filters: Tensor, // (128, 201)
    window: Vec<f32>,    // (400,)
    conv1: Conv,
    conv2: Conv,
    blocks: Vec<Block>,
    pd_w: Tensor,
    pd_b: Tensor,
}

struct Block {
    attn_ln: LayerNorm,
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    fsmn: Vec<f32>, // (1280, 31) depthwise taps
    mlp_ln: LayerNorm,
    mlp1: Lin,
    mlp2: Lin,
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let (t, c) = x.dims2()?;
    let half = c / 2;
    let a = x.narrow(1, 0, half)?;
    let b = x.narrow(1, half, half)?;
    let _ = t;
    Ok(Tensor::cat(&[&b.neg()?, &a], 1)?)
}

impl Tok {
    pub fn load(w: &Weights) -> Result<Self> {
        let p = "tokenizer.encoder";
        let mut blocks = Vec::new();
        for i in 0..6 {
            let b = format!("{p}.blocks.{i}");
            let fsmn = w
                .get(&format!("{b}.attn.fsmn_block.weight"))?
                .reshape((N_STATE, 31))?
                .flatten_all()?
                .to_vec1::<f32>()?;
            blocks.push(Block {
                attn_ln: w.ln(&format!("{b}.attn_ln"), 1e-5)?,
                q: w.lin(&format!("{b}.attn.query"))?,
                k: w.lin(&format!("{b}.attn.key"))?,
                v: w.lin(&format!("{b}.attn.value"))?,
                out: w.lin(&format!("{b}.attn.out"))?,
                fsmn,
                mlp_ln: w.ln(&format!("{b}.mlp_ln"), 1e-5)?,
                mlp1: w.lin(&format!("{b}.mlp.0"))?,
                mlp2: w.lin(&format!("{b}.mlp.2"))?,
            });
        }
        Ok(Self {
            mel_filters: w.get("tokenizer._mel_filters")?,
            window: w.get("tokenizer.window")?.flatten_all()?.to_vec1::<f32>()?,
            conv1: Conv::sym(w.get(&format!("{p}.conv1.weight"))?, Some(w.get(&format!("{p}.conv1.bias"))?), 1, 2, 1),
            conv2: Conv::sym(w.get(&format!("{p}.conv2.weight"))?, Some(w.get(&format!("{p}.conv2.bias"))?), 1, 2, 1),
            blocks,
            pd_w: w.get("tokenizer.quantizer._codebook.project_down.weight")?,
            pd_b: w.get("tokenizer.quantizer._codebook.project_down.bias")?,
        })
    }

    /// log-mel exactly as S3Tokenizer.log_mel_spectrogram: stft(center, hann),
    /// drop the last frame, power, mel, log10 clamp, max-8 floor, (x+4)/4.
    pub fn log_mel(&self, y: &[f32]) -> Result<Tensor> {
        let n = y.len();
        let pad = N_FFT / 2;
        // torch.stft centre padding is REFLECT, not zeros
        let mut padded = vec![0f32; n + 2 * pad];
        padded[pad..pad + n].copy_from_slice(y);
        for i in 0..pad {
            padded[pad - 1 - i] = y[(i + 1).min(n - 1)];
            padded[pad + n + i] = y[n.saturating_sub(2 + i)];
        }
        let frames = 1 + n / HOP;
        let bins = N_FFT / 2 + 1;
        // periodic hann from the checkpoint
        let win = &self.window;
        let mut mags = vec![0f32; bins * (frames - 1)];
        let mut buf = vec![0f32; N_FFT];
        for f in 0..frames - 1 {
            let off = f * HOP;
            for i in 0..N_FFT {
                buf[i] = padded[off + i] * win[i];
            }
            for k in 0..bins {
                let (mut re, mut im) = (0f32, 0f32);
                let a = -2.0 * std::f64::consts::PI * (k as f64) / N_FFT as f64;
                for i in 0..N_FFT {
                    let ang = a * i as f64;
                    re += buf[i] * ang.cos() as f32;
                    im += buf[i] * ang.sin() as f32;
                }
                mags[k * (frames - 1) + f] = re * re + im * im;
            }
        }
        let mags = Tensor::from_slice(&mags, (bins, frames - 1), &Device::Cpu)?;
        let mel = self.mel_filters.matmul(&mags)?; // (128, T)
        let logmel = mel.clamp(1e-10, f32::MAX)?.log()?.affine(1.0 / 10f64.ln(), 0.0)?;
        let mx = logmel.max_all()?.to_scalar::<f32>()?;
        let floor = logmel.affine(0.0, (mx - 8.0) as f64)?;
        let logmel = logmel.maximum(&floor)?;
        Ok(logmel.affine(0.25, 1.0)?)
    }

    fn fsmn(&self, v: &Tensor, taps: &[f32]) -> Result<Tensor> {
        // v (T, 1280) -> depthwise conv k=31, pad 15/15, plus the input
        let (t, c) = v.dims2()?;
        let flat = v.flatten_all()?.to_vec1::<f32>()?;
        let mut out = vec![0f32; t * c];
        for ch in 0..c {
            let row = &taps[ch * 31..(ch + 1) * 31];
            for i in 0..t {
                let mut acc = 0f32;
                for (ki, wv) in row.iter().enumerate() {
                    let idx = i as i64 + ki as i64 - 15;
                    if idx >= 0 && (idx as usize) < t {
                        acc += wv * flat[idx as usize * c + ch];
                    }
                }
                out[i * c + ch] = acc + flat[i * c + ch];
            }
        }
        Ok(Tensor::from_slice(&out, (t, c), &Device::Cpu)?)
    }

    fn rotary(&self, x: &Tensor, t: usize) -> Result<Tensor> {
        // x (T, 1280) viewed as heads; rotary over the 64-d head with the first
        // t rows of the 10000^-i table
        let mut cos = vec![0f32; t * HD];
        let mut sin = vec![0f32; t * HD];
        for i in 0..t {
            for d in 0..HD / 2 {
                let inv = 1.0 / 10000f64.powf((d as f64) / (HD as f64 / 2.0));
                let ang = i as f64 * inv;
                let (s, c) = (ang.sin() as f32, ang.cos() as f32);
                cos[i * HD + d] = c;
                cos[i * HD + d + HD / 2] = c;
                sin[i * HD + d] = s;
                sin[i * HD + d + HD / 2] = s;
            }
        }
        // per-head: (t*N_HEAD, HD); rotate_half pairs within each 64-d head
        let xh = x.reshape((t * N_HEAD, HD))?;
        let rot = rotate_half(&xh)?;
        let cos = Tensor::from_slice(&cos, (t, HD), &Device::Cpu)?;
        let sin = Tensor::from_slice(&sin, (t, HD), &Device::Cpu)?;
        let cos = cos
            .unsqueeze(1)?
            .broadcast_as((t, N_HEAD, HD))?
            .reshape((t * N_HEAD, HD))?;
        let sin = sin
            .unsqueeze(1)?
            .broadcast_as((t, N_HEAD, HD))?
            .reshape((t * N_HEAD, HD))?;
        let y = (xh.broadcast_mul(&cos)? + rot.broadcast_mul(&sin)?)?;
        Ok(y.reshape((t, N_STATE))?)
    }

    /// 16 kHz mono f32 -> token ids
    pub fn encode(&self, y: &[f32]) -> Result<Vec<u32>> {
        let mel = self.log_mel(y)?; // (128, T)
        let x = gelu(&self.conv1.fwd(&mel)?)?;
        let x = gelu(&self.conv2.fwd(&x)?)?; // (1280, T/4)
        let mut h = x.transpose(0, 1)?.contiguous()?; // (T', 1280)
        let t = h.dim(0)?;
        // reference scales q and k each by head_dim^-0.25, so the score scale is
        // head_dim^-0.5 = 0.125 (not 0.3536).
        let scale = (HD as f64).powf(-0.5);
        for b in &self.blocks {
            let a = b.attn_ln.fwd(&h)?;
            let q = b.q.fwd(&a)?;
            let k = b.k.fwd(&a)?;
            let v = b.v.fwd(&a)?;
            let qr = self.rotary(&q, t)?;
            let kr = self.rotary(&k, t)?;
            let fsm = self.fsmn(&v, &b.fsmn)?;
            // heads
            let qh = qr.reshape((t, N_HEAD, HD))?.transpose(0, 1)?.contiguous()?;
            let kh = kr.reshape((t, N_HEAD, HD))?.transpose(0, 1)?.contiguous()?;
            let vh = v.reshape((t, N_HEAD, HD))?.transpose(0, 1)?.contiguous()?;
            let scores = (qh.matmul(&kh.transpose(1, 2)?.contiguous()?)? * scale)?;
            let m = scores.max_keepdim(D::Minus1)?;
            let e = scores.broadcast_sub(&m)?.exp()?;
            let s = e.sum_keepdim(D::Minus1)?;
            let att = e.broadcast_div(&s)?;
            let ctx = att.matmul(&vh)?;
            let ctx = ctx.transpose(0, 1)?.contiguous()?.reshape((t, N_STATE))?;
            let o = (b.out.fwd(&ctx)? + fsm)?;
            h = (&h + &o)?;
            let m2 = b.mlp_ln.fwd(&h)?;
            let f = b.mlp2.fwd(&gelu(&b.mlp1.fwd(&m2)?)?)?;
            h = (&h + &f)?;
        }
        // FSQ head
        let proj = h.matmul(&self.pd_w.t()?.contiguous()?)?.broadcast_add(&self.pd_b)?; // (T,8)
        let proj = proj.tanh()?.affine(0.9990000128746033, 0.0)?.affine(1.0, 0.0)?;
        let vals = proj.flatten_all()?.to_vec1::<f32>()?;
        let mut out = Vec::with_capacity(t);
        for i in 0..t {
            let mut idx = 0u32;
            let mut pw = 1u32;
            for d in 0..8 {
                let digit = (vals[i * 8 + d].round() as i32 + 1).clamp(0, 2) as u32;
                idx += digit * pw;
                pw *= 3;
            }
            out.push(idx);
        }
        Ok(out)
    }
}
