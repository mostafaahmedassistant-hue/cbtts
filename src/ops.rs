//! Small tensor helpers shared by the ported modules.
use candle_core::{DType, Device, Result, Tensor, D};

pub fn cpu() -> Device {
    Device::Cpu
}

pub fn f32t(t: &Tensor) -> Result<Tensor> {
    t.to_dtype(DType::F32)
}

/// A linear layer stored as weight-transposed (in, out) so the hot path is a plain matmul.
pub struct Lin {
    pub w: Tensor, // (in, out)
    pub b: Option<Tensor>,
}

impl Lin {
    pub fn new(w: Tensor, b: Option<Tensor>) -> Result<Self> {
        Ok(Self {
            w: w.t()?.contiguous()?,
            b,
        })
    }
    /// x: (T, in) -> (T, out)
    pub fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let mut y = x.matmul(&self.w)?;
        if let Some(b) = &self.b {
            y = y.broadcast_add(b)?;
        }
        Ok(y)
    }
}

/// 1-D convolution with explicit (possibly asymmetric) zero padding.
pub struct Conv {
    pub w: Tensor, // (out, in, k)
    pub b: Option<Tensor>,
    pub pad_l: usize,
    pub pad_r: usize,
    pub stride: usize,
    pub dilation: usize,
}

impl Conv {
    pub fn new(w: Tensor, b: Option<Tensor>, pad_l: usize, pad_r: usize, stride: usize, dilation: usize) -> Self {
        Self { w, b, pad_l, pad_r, stride, dilation }
    }
    /// symmetric padding helper
    pub fn sym(w: Tensor, b: Option<Tensor>, pad: usize, stride: usize, dilation: usize) -> Self {
        Self::new(w, b, pad, pad, stride, dilation)
    }
    /// x: (in, T) -> (out, T'), implemented as im2col + matmul so the output
    /// length follows PyTorch's formula exactly.
    pub fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let x = if self.pad_l + self.pad_r > 0 {
            x.pad_with_zeros(D::Minus1, self.pad_l, self.pad_r)?
        } else {
            x.clone()
        };
        let (c_in, t_pad) = x.dims2()?;
        let (c_out, _c, k) = self.w.dims3()?;
        let span = self.dilation * (k - 1) + 1;
        if t_pad < span {
            candle_core::bail!("conv input {t_pad} shorter than kernel span {span}");
        }
        let out_len = (t_pad - span) / self.stride + 1;
        let idx: Vec<u32> = (0..out_len).map(|j| (j * self.stride) as u32).collect();
        let idx = Tensor::from_vec(idx, (out_len,), x.device())?;
        let mut parts = Vec::with_capacity(k);
        for kk in 0..k {
            let seg = x.narrow(1, kk * self.dilation, (out_len - 1) * self.stride + 1)?.contiguous()?;
            parts.push(seg.index_select(&idx, 1)?.unsqueeze(1)?);
        }
        // (c_in, k, out_len) so the flattening matches weight (out, in, k) order
        let cols = Tensor::cat(&parts, 1)?.reshape((c_in * k, out_len))?.contiguous()?;
        let w2 = self.w.reshape((c_out, c_in * k))?;
        let mut y = w2.matmul(&cols)?; // (c_out, out_len)
        if let Some(b) = &self.b {
            y = y.broadcast_add(&b.reshape((c_out, 1))?)?;
        }
        Ok(y)
    }
}

pub struct ConvT {
    pub w: Tensor, // (in, out, k)
    pub b: Option<Tensor>,
    pub stride: usize,
    pub padding: usize,
}

impl ConvT {
    pub fn new(w: Tensor, b: Option<Tensor>, stride: usize, padding: usize) -> Self {
        Self { w, b, stride, padding }
    }
    /// x: (in, T) -> (out, T'). PyTorch semantics:
    /// out[o, t*stride - padding + k] += sum_i x[i, t] * w[i, o, k]
    pub fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let (c_in, t) = x.dims2()?;
        let (_ci, c_out, k) = self.w.dims3()?;
        let out_len = (t - 1) * self.stride + k - 2 * self.padding;
        let bias = match &self.b {
            Some(b) => b.flatten_all()?.to_vec1::<f32>()?,
            None => vec![0.0f32; c_out],
        };
        let mut acc = vec![0.0f32; c_out * out_len];
        for o in 0..c_out {
            for j in 0..out_len {
                acc[o * out_len + j] = bias[o];
            }
        }
        let xt = x.t()?.contiguous()?; // (T, in)
        for kk in 0..k {
            let wk = self.w.narrow(2, kk, 1)?.reshape((c_in, c_out))?; // (in, out)
            let m = xt.matmul(&wk)?; // (T, out)
            let m = m.to_vec2::<f32>()?;
            for tt in 0..t {
                let j = tt as isize * self.stride as isize - self.padding as isize + kk as isize;
                if j < 0 || j >= out_len as isize {
                    continue;
                }
                let j = j as usize;
                for o in 0..c_out {
                    acc[o * out_len + j] += m[tt][o];
                }
            }
        }
        Tensor::from_vec(acc, (c_out, out_len), x.device())
    }
}

pub struct LayerNorm {
    pub w: Tensor,
    pub b: Tensor,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(w: Tensor, b: Tensor, eps: f32) -> Self {
        Self { w, b, eps }
    }
    pub fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        candle_nn::ops::layer_norm(x, &self.w, &self.b, self.eps)
    }
}

/// x: (C, T) -> layer norm over channels
pub fn ln_channels(ln: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    ln.fwd(&x.t()?.contiguous()?)?.t()?.contiguous()
}

pub fn elu(x: &Tensor) -> Result<Tensor> {
    let pos = x.relu()?;
    let neg = (x.exp()? - 1.0)?.clamp(-1e30f64, 0.0)?;
    Ok((pos + neg)?)
}

pub fn mish(x: &Tensor) -> Result<Tensor> {
    candle_nn::ops::mish(x)
}

pub fn silu(x: &Tensor) -> Result<Tensor> {
    candle_nn::ops::silu(x)
}

pub fn gelu(x: &Tensor) -> Result<Tensor> {
    x.gelu_erf()
}

pub fn leaky_relu(x: &Tensor, slope: f64) -> Result<Tensor> {
    candle_nn::ops::leaky_relu(x, slope)
}

/// Snake activation on (C, T) with per-channel alpha.
pub fn snake(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    let c = x.dim(0)?;
    let a = alpha.reshape((c, 1))?;
    let xa = x.broadcast_mul(&a)?;
    let s = xa.sin()?.sqr()?;
    let inv = (a + 1e-9)?.recip()?;
    x + s.broadcast_mul(&inv)?
}

/// Multi-head self attention over (T, d) with no bias in q/k/v (diffusers Attention layout).
pub struct Mha {
    pub q: Lin,
    pub k: Lin,
    pub v: Lin,
    pub out: Lin,
    pub heads: usize,
    pub dim_head: usize,
}

impl Mha {
    pub fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let (t, _) = x.dims2()?;
        let h = self.heads;
        let dh = self.dim_head;
        let q = self.q.fwd(x)?.reshape((t, h, dh))?.transpose(0, 1)?;
        let k = self.k.fwd(x)?.reshape((t, h, dh))?.transpose(0, 1)?;
        let v = self.v.fwd(x)?.reshape((t, h, dh))?.transpose(0, 1)?;
        let scale = 1.0 / (dh as f64).sqrt();
        let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * scale)?;
        let probs = candle_nn::ops::softmax(&scores, D::Minus1)?;
        let o = probs.matmul(&v.contiguous()?)?; // (H, T, dh)
        let o = o.transpose(0, 1)?.contiguous()?.reshape((t, h * dh))?;
        self.out.fwd(&o)
    }
}

pub fn rms_last(x: &Tensor) -> Result<Tensor> {
    let d = *x.dims().last().unwrap();
    let n = x.reshape((x.elem_count() / d, d))?;
    let s = n.sqr()?.sum(D::Minus1)?.sqrt()?;
    s.reshape((x.elem_count() / d, 1))
}

// ---------------------------------------------------------------- STFT / ISTFT
// Verified against torch.stft / torch.istft with n_fft=16, hop=4, periodic hann
// window, center=True (reflect padding): see harness/test_istft5.py.

pub fn hann_periodic(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
        .collect()
}

fn reflect_pad(x: &[f32], pad: usize) -> Vec<f64> {
    let l = x.len();
    let mut out = vec![0.0f64; l + 2 * pad];
    for i in 0..pad {
        out[i] = x[pad - i] as f64;
        out[pad + l + i] = x[l - 2 - i] as f64;
    }
    for i in 0..l {
        out[pad + i] = x[i] as f64;
    }
    out
}

/// Returns (real, imag) each of shape (n_bins, n_frames), row-major.
pub fn stft_center(x: &[f32], n_fft: usize, hop: usize) -> (Vec<f64>, Vec<f64>, usize, usize) {
    let w = hann_periodic(n_fft);
    let xp = reflect_pad(x, n_fft / 2);
    let n_frames = 1 + (xp.len() - n_fft) / hop;
    let n_bins = n_fft / 2 + 1;
    let mut re = vec![0.0f64; n_bins * n_frames];
    let mut im = vec![0.0f64; n_bins * n_frames];
    for f in 0..n_frames {
        for k in 0..n_bins {
            let mut sr = 0.0f64;
            let mut si = 0.0f64;
            for n in 0..n_fft {
                let v = xp[f * hop + n] * w[n];
                let ang = 2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / (n_fft as f64);
                sr += v * ang.cos();
                si -= v * ang.sin();
            }
            re[k * n_frames + f] = sr;
            im[k * n_frames + f] = si;
        }
    }
    (re, im, n_bins, n_frames)
}

/// Inverse of `stft_center` (torch.istft convention: normalised inverse DFT,
/// windowed overlap-add divided by the squared-window envelope, centre cropped).
pub fn istft_center(re: &[f64], im: &[f64], n_fft: usize, hop: usize, n_bins: usize, n_frames: usize) -> Vec<f32> {
    let w = hann_periodic(n_fft);
    let full = (n_frames - 1) * hop + n_fft;
    let mut acc = vec![0.0f64; full];
    let mut env = vec![0.0f64; full];
    let inv_n = 1.0 / n_fft as f64;
    let mut frame = vec![0.0f64; n_fft];
    for f in 0..n_frames {
        // build the full hermitian spectrum then inverse DFT
        for n in 0..n_fft {
            let mut s = 0.0f64;
            for k in 0..n_fft {
                // bin k of the full spectrum
                let (br, bi) = if k < n_bins {
                    (re[k * n_frames + f], im[k * n_frames + f])
                } else {
                    let kk = n_fft - k;
                    (re[kk * n_frames + f], -im[kk * n_frames + f])
                };
                let ang = 2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / (n_fft as f64);
                s += br * ang.cos() - bi * ang.sin();
            }
            frame[n] = s * inv_n;
        }
        for n in 0..n_fft {
            acc[f * hop + n] += frame[n] * w[n];
            env[f * hop + n] += w[n] * w[n];
        }
    }
    let trim = n_fft / 2;
    let out_len = full - 2 * trim;
    let mut out = vec![0.0f32; out_len];
    for i in 0..out_len {
        let e = env[trim + i];
        out[i] = (acc[trim + i] / e) as f32;
    }
    out
}

/// Repeat each element `r` times (nearest-neighbour upsample of a (T,) signal).
pub fn repeat_each(x: &[f32], r: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len() * r);
    for &v in x {
        for _ in 0..r {
            out.push(v);
        }
    }
    out
}

/// Repeat each row `r` times for a (T, C) tensor held as Vec<Vec<f32>>.
pub fn repeat_rows(x: &[Vec<f32>], r: usize) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(x.len() * r);
    for row in x {
        for _ in 0..r {
            out.push(row.clone());
        }
    }
    out
}

pub fn tensor_2d(data: &[f32], rows: usize, cols: usize, dev: &Device) -> Result<Tensor> {
    Tensor::from_vec(data.to_vec(), (rows, cols), dev)
}
