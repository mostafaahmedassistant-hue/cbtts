//! HiFTGenerator (NSF source + iSTFTNet vocoder) and ConvRNNF0Predictor,
//! ported from chatterbox/models/s3gen/{hifigan.py,f0_predictor.py}
use crate::w::Weights;
use crate::ops::*;
use candle_core::{Result, Tensor};

pub struct F0Predictor {
    convs: Vec<Conv>,
    lin: Lin,
}

impl F0Predictor {
    pub fn load(w: &Weights, base: &str) -> Result<Self> {
        let mut convs = Vec::new();
        for i in [0, 2, 4, 6, 8] {
            convs.push(w.conv(&format!("{base}.condnet.{i}"), 1, 1, 1)?);
        }
        Ok(Self {
            convs,
            lin: w.lin(&format!("{base}.classifier"))?,
        })
    }

    /// mel: (80, T) -> (T,)
    pub fn fwd(&self, mel: &Tensor) -> Result<Vec<f32>> {
        let mut x = mel.clone();
        for c in &self.convs {
            x = elu(&c.fwd(&x)?)?;
        }
        let y = self.lin.fwd(&x.t()?.contiguous()?)?; // (T,1)
        let v = y.abs()?.flatten_all()?.to_vec1::<f32>()?;
        Ok(v)
    }
}

pub struct ResBlock {
    c1: Vec<Conv>,
    c2: Vec<Conv>,
    a1: Vec<Tensor>,
    a2: Vec<Tensor>,
}

impl ResBlock {
    pub fn load(w: &Weights, base: &str, k: usize, dilations: &[usize], ch: usize) -> Result<Self> {
        let mut c1 = Vec::new();
        let mut c2 = Vec::new();
        let mut a1 = Vec::new();
        let mut a2 = Vec::new();
        for (i, &d) in dilations.iter().enumerate() {
            let p = (k * d - d) / 2;
            c1.push(w.conv(&format!("{base}.convs1.{i}"), p, 1, d)?);
            c2.push(w.conv(&format!("{base}.convs2.{i}"), (k - 1) / 2, 1, 1)?);
            a1.push(w.get(&format!("{base}.activations1.{i}.alpha"))?);
            a2.push(w.get(&format!("{base}.activations2.{i}.alpha"))?);
            let _ = ch;
        }
        Ok(Self { c1, c2, a1, a2 })
    }

    pub fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for i in 0..self.c1.len() {
            let xt = snake(&x, &self.a1[i])?;
            let xt = self.c1[i].fwd(&xt)?;
            let xt = snake(&xt, &self.a2[i])?;
            let xt = self.c2[i].fwd(&xt)?;
            x = (xt + x)?;
        }
        Ok(x)
    }
}

pub struct Hift {
    pub f0: F0Predictor,
    conv_pre: Conv,
    ups: Vec<ConvT>,
    source_downs: Vec<Conv>,
    source_resblocks: Vec<ResBlock>,
    resblocks: Vec<ResBlock>,
    conv_post: Conv,
    l_linear: Lin,
    pub trace: Option<std::path::PathBuf>,
}

const UPS_RATES: [usize; 3] = [8, 5, 3];
const UPS_KERNELS: [usize; 3] = [16, 11, 7];
const SR: f64 = 24000.0;
const HOP: usize = 4;
const N_FFT: usize = 16;
const NB_HARMONICS: usize = 8;
const SINE_AMP: f64 = 0.1;
const NOISE_STD: f64 = 0.003;
const VOICED_THRESHOLD: f32 = 10.0;

impl Hift {
    pub fn load(w: &Weights, base: &str) -> Result<Self> {
        let mut ups = Vec::new();
        for (i, (&u, &k)) in UPS_RATES.iter().zip(UPS_KERNELS.iter()).enumerate() {
            ups.push(w.convt(&format!("{base}.ups.{i}"), u, (k - u) / 2)?);
        }
        let downsample_rates: [usize; 3] = [1, UPS_RATES[2], UPS_RATES[1]];
        let mut cum = 1usize;
        let mut cum_rates = Vec::new();
        for r in downsample_rates {
            cum *= r;
            cum_rates.push(cum);
        }
        // downsample_cum_rates[::-1]
        let cum_rev: Vec<usize> = cum_rates.iter().rev().cloned().collect();
        let sr_kernels = [7usize, 7, 11];
        let sr_dils: [&[usize]; 3] = [&[1, 3, 5], &[1, 3, 5], &[1, 3, 5]];
        let mut source_downs = Vec::new();
        let mut source_resblocks = Vec::new();
        for i in 0..3 {
            let u = cum_rev[i];
            let ch = 512 >> (i + 1);
            if u == 1 {
                source_downs.push(w.conv(&format!("{base}.source_downs.{i}"), 0, 1, 1)?);
            } else {
                source_downs.push(w.conv(
                    &format!("{base}.source_downs.{i}"),
                    u / 2,
                    u,
                    1,
                )?);
            }
            source_resblocks.push(ResBlock::load(
                w,
                &format!("{base}.source_resblocks.{i}"),
                sr_kernels[i],
                sr_dils[i],
                ch,
            )?);
        }
        let mut resblocks = Vec::new();
        for i in 0..3 {
            for j in 0..3 {
                let k = [3usize, 7, 11][j];
                let ch = 512 >> (i + 1);
                resblocks.push(ResBlock::load(
                    w,
                    &format!("{base}.resblocks.{}", i * 3 + j),
                    k,
                    &[1, 3, 5],
                    ch,
                )?);
            }
        }
        Ok(Self {
            f0: F0Predictor::load(w, &format!("{base}.f0_predictor"))?,
            conv_pre: w.conv(&format!("{base}.conv_pre"), 3, 1, 1)?,
            ups,
            source_downs,
            source_resblocks,
            resblocks,
            conv_post: w.conv(&format!("{base}.conv_post"), 3, 1, 1)?,
            l_linear: w.lin(&format!("{base}.m_source.l_linear"))?,
            trace: None,
        })
    }

    fn dump(&self, t: &Tensor, name: &str) -> Result<()> {
        if let Some(dir) = &self.trace {
            t.contiguous()?.to_dtype(candle_core::DType::F32)?.write_npy(dir.join(format!("{name}.npy")))?;
        }
        Ok(())
    }

    /// mel: (80, T). `phase` has 9 entries, `sine_noise` is (9, L) row-major,
    /// `nsf_noise` is unused by the reference implementation's output but is
    /// drawn there; kept as an argument so the harness matches draw-for-draw.
    pub fn fwd(
        &self,
        mel: &Tensor,
        phase: &[f32],
        sine_noise: &[f32],
        _nsf_noise: &[f32],
    ) -> Result<Vec<f32>> {
        let t = mel.dim(1)?;
        let f0 = self.f0.fwd(mel)?;
        let up_scale: usize = UPS_RATES.iter().product::<usize>() * HOP; // 480
        let l = t * up_scale;
        let f0_up = repeat_each(&f0, up_scale);

        // ---- NSF source (SineGen + l_linear + tanh)
        let nh = NB_HARMONICS + 1;
        let mut waves = vec![0.0f32; nh * l];
        for i in 0..nh {
            let mut cum = 0.0f32;
            let ph = if i == 0 { 0.0f32 } else { phase[i] };
            for n in 0..l {
                cum += f0_up[n] * (i as f32 + 1.0) / SR as f32;
                let theta = 2.0 * std::f64::consts::PI * (cum % 1.0) as f64 + ph as f64;
                let sine = SINE_AMP * theta.sin();
                let uv = if f0_up[n] > VOICED_THRESHOLD { 1.0f32 } else { 0.0 };
                let noise_amp = uv * NOISE_STD as f32 + (1.0 - uv) * (SINE_AMP / 3.0) as f32;
                let noise = noise_amp * sine_noise[i * l + n];
                waves[i * l + n] = sine as f32 * uv + noise;
            }
        }
        // (L, 9) -> l_linear -> tanh
        let mut merge = vec![0.0f32; l];
        let wts = self.l_linear.w.flatten_all()?.to_vec1::<f32>()?; // (9,1) -> 9
        let bias = self.l_linear.b.as_ref().unwrap().flatten_all()?.to_vec1::<f32>()?[0];
        for n in 0..l {
            let mut s = bias;
            for i in 0..nh {
                s += wts[i] * waves[i * l + n];
            }
            merge[n] = s.tanh();
        }

        self.dump(&Tensor::from_vec(merge.clone(), (1, l), mel.device())?, "v_src")?;

        // ---- source STFT
        let (sre, sim, nb, nf) = stft_center(&merge, N_FFT, HOP);
        let mut s_stft = vec![0.0f32; 2 * nb * nf];
        for i in 0..nb * nf {
            s_stft[i] = sre[i] as f32;
            s_stft[nb * nf + i] = sim[i] as f32;
        }
        let s_stft = Tensor::from_vec(s_stft, (2 * nb, nf), mel.device())?;
        self.dump(&s_stft.narrow(0, 0, nb)?.contiguous()?, "v_sstft_re")?;
        self.dump(&s_stft.narrow(0, nb, nb)?.contiguous()?, "v_sstft_im")?;

        // ---- mel decoder
        let mut x = self.conv_pre.fwd(mel)?;
        self.dump(&x, "v_conv_pre")?;
        for i in 0..3 {
            x = leaky_relu(&x, 0.1)?;
            x = self.ups[i].fwd(&x)?;
            self.dump(&x, &format!("v_up{i}"))?;
            if i == 2 {
                // ReflectionPad1d((1, 0))
                let c = x.dim(0)?;
                let len = x.dim(1)?;
                let head = x.narrow(1, 1, 1)?;
                let _ = c;
                x = Tensor::cat(&[&head, &x], 1)?;
                let _ = len;
            }
            let si = self.source_resblocks[i].fwd(&self.source_downs[i].fwd(&s_stft)?)?;
            x = (&x + &si)?;
            let mut xs: Option<Tensor> = None;
            for j in 0..3 {
                let r = self.resblocks[i * 3 + j].fwd(&x)?;
                xs = Some(match xs {
                    None => r,
                    Some(acc) => (&acc + &r)?,
                });
            }
            x = (xs.unwrap() / 3.0)?;
        }
        x = leaky_relu(&x, 0.01)?;
        let x = self.conv_post.fwd(&x)?; // (18, frames)
        self.dump(&x, "v_conv_post")?;

        let frames = x.dim(1)?;
        let mag_t = x.narrow(0, 0, N_FFT / 2 + 1)?.exp()?.clamp(0.0f64, 1e2f64)?;
        let ph_t = x.narrow(0, N_FFT / 2 + 1, N_FFT / 2 + 1)?.sin()?;
        let real = mag_t.broadcast_mul(&ph_t.cos()?)?;
        let imag = mag_t.broadcast_mul(&ph_t.sin()?)?;
        let re = real.flatten_all()?.to_vec1::<f32>()?;
        let im = imag.flatten_all()?.to_vec1::<f32>()?;
        let re64: Vec<f64> = re.iter().map(|v| *v as f64).collect();
        let im64: Vec<f64> = im.iter().map(|v| *v as f64).collect();
        let wav = istft_center(&re64, &im64, N_FFT, HOP, N_FFT / 2 + 1, frames);
        Ok(wav.iter().map(|v| v.clamp(-0.99, 0.99)).collect())
    }
}
