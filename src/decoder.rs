// Meanflow CFM decoder (ConditionalDecoder) for S3Gen: 4 down + 12 mid + 4 up
// blocks at 256 channels, single Euler step pair, 80-bin mel out.
use crate::safet::Ckpt;
use anyhow::Result;
use candle_core::{Device, Tensor, D};

const DIM: usize = 256;
const HEADS: usize = 8;
const DH: usize = 64;
const TE: usize = 1024;
const INNER: usize = 1024;

fn ln_c(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    // x (C, T): normalise over the channel dim
    let xt = x.transpose(0, 1)?.contiguous()?;
    let mean = xt.mean_keepdim(D::Minus1)?;
    let xc = xt.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let denom = (var + eps)?.sqrt()?;
    let n = xc.broadcast_div(&denom)?.broadcast_mul(w)?.broadcast_add(b)?;
    Ok(n.transpose(0, 1)?.contiguous()?)
}

fn group_norm(x: &Tensor, w: &Tensor, b: &Tensor, groups: usize) -> Result<Tensor> {
    // x (C, T), normalise each group of C/groups channels over (channels, time)
    let c = x.dim(0)?;
    let t = x.dim(1)?;
    let per = c / groups;
    let v = x.flatten_all()?.to_vec1::<f32>()?;
    let mut out = vec![0f32; c * t];
    for g in 0..groups {
        let mut sum = 0f64;
        let mut sq = 0f64;
        for ch in 0..per {
            let base = (g * per + ch) * t;
            for i in 0..t {
                let val = v[base + i] as f64;
                sum += val;
                sq += val * val;
            }
        }
        let n = (per * t) as f64;
        let mean = sum / n;
        let var = sq / n - mean * mean;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for ch in 0..per {
            let base = (g * per + ch) * t;
            for i in 0..t {
                out[base + i] = (((v[base + i] as f64 - mean) * inv) as f32);
            }
        }
    }
    let mut y = Tensor::from_slice(&out, (c, t), &Device::Cpu)?;
    let wv = w.reshape((c, 1))?;
    let bv = b.reshape((c, 1))?;
    y = y.broadcast_mul(&wv)?.broadcast_add(&bv)?;
    Ok(y)
}

fn mish(x: &Tensor) -> Result<Tensor> {
    // x * tanh(softplus(x))
    let sp = (x.exp()? + 1.0)?.log()?;
    Ok(x.mul(&sp.tanh()?)?)
}

fn gelu(x: &Tensor) -> Result<Tensor> {
    // diffusers GELU (exact erf)
    let v = x.flatten_all()?.to_vec1::<f32>()?;
    let out: Vec<f32> = v
        .iter()
        .map(|&z| 0.5 * z * (1.0 + erf(z as f64 / std::f64::consts::SQRT_2) as f32))
        .collect();
    Ok(Tensor::from_slice(&out, x.shape(), &Device::Cpu)?)
}

fn erf(x: f64) -> f64 {
    // Abramowitz-Stegun 7.1.26
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-x * x).exp();
    if x >= 0.0 {
        y
    } else {
        -y
    }
}

fn conv_causal(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    // x (C, T), w (O, C, K), left pad K-1
    let (c, t) = x.dims2()?;
    let o = w.dim(0)?;
    let k = w.dim(2)?;
    let z = Tensor::zeros((c, k - 1), x.dtype(), &Device::Cpu)?;
    let padded = Tensor::cat(&[&z, x], 1)?;
    let mut acc: Option<Tensor> = None;
    for i in 0..k {
        let slice = padded.narrow(1, i, t)?;
        let wk = w.narrow(2, i, 1)?.reshape((o, c))?;
        let part = wk.matmul(&slice)?;
        acc = Some(match acc {
            Some(a) => (a + part)?,
            None => part,
        });
    }
    let mut out = acc.unwrap();
    out = out.broadcast_add(&b.reshape((o, 1))?)?;
    Ok(out)
}

fn conv_point(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let c = x.dim(0)?;
    let o = w.dim(0)?;
    let wk = w.reshape((o, c))?;
    Ok(wk.matmul(x)?.broadcast_add(&b.reshape((o, 1))?)?)
}

struct Block1D {
    w: Tensor, b: Tensor,
    ln_w: Tensor, ln_b: Tensor,
}

impl Block1D {
    fn load(ck: &Ckpt, p: &str, cin: usize, cout: usize) -> Result<Self> {
        Ok(Self {
            w: ck.t3(&format!("{p}.block.0.weight"), cout, cin, 3)?,
            b: ck.t1(&format!("{p}.block.0.bias"), cout)?,
            ln_w: ck.t1(&format!("{p}.block.2.weight"), cout)?,
            ln_b: ck.t1(&format!("{p}.block.2.bias"), cout)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = conv_causal(x, &self.w, &self.b)?;
        let h = ln_c(&h, &self.ln_w, &self.ln_b, 1e-5)?;
        mish(&h)
    }
}

struct Resnet {
    b1: Block1D,
    b2: Block1D,
    mlp_w: Tensor, mlp_b: Tensor,
    res_w: Tensor, res_b: Tensor,
}

impl Resnet {
    fn load(ck: &Ckpt, p: &str, cin: usize, cout: usize) -> Result<Self> {
        Ok(Self {
            b1: Block1D::load(ck, &format!("{p}.block1"), cin, cout)?,
            b2: Block1D::load(ck, &format!("{p}.block2"), cout, cout)?,
            mlp_w: ck.t2(&format!("{p}.mlp.1.weight"), cout, TE)?,
            mlp_b: ck.t1(&format!("{p}.mlp.1.bias"), cout)?,
            res_w: ck.t3(&format!("{p}.res_conv.weight"), cout, cin, 1)?,
            res_b: ck.t1(&format!("{p}.res_conv.bias"), cout)?,
        })
    }
    fn forward(&self, x: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let mut h = self.b1.forward(x)?;
        // mlp: Mish() then Linear
        let te = mish(temb)?;
        let te = te.matmul(&self.mlp_w.t()?.contiguous()?)?.broadcast_add(&self.mlp_b)?;
        h = h.broadcast_add(&te.reshape((te.dim(1)?, 1))?)?;
        let h = self.b2.forward(&h)?;
        let res = conv_point(x, &self.res_w, &self.res_b)?;
        Ok((h + res)?)
    }
}

struct Btb {
    n1w: Tensor, n1b: Tensor,
    wq: Tensor, wk: Tensor, wv: Tensor,
    ow: Tensor, ob: Tensor,
    n3w: Tensor, n3b: Tensor,
    geglu_w: Tensor, geglu_b: Tensor,
    ff_w: Tensor, ff_b: Tensor,
}

impl Btb {
    fn load(ck: &Ckpt, p: &str) -> Result<Self> {
        Ok(Self {
            n1w: ck.t1(&format!("{p}.norm1.weight"), DIM)?,
            n1b: ck.t1(&format!("{p}.norm1.bias"), DIM)?,
            wq: ck.t2(&format!("{p}.attn1.to_q.weight"), HEADS * DH, DIM)?,
            wk: ck.t2(&format!("{p}.attn1.to_k.weight"), HEADS * DH, DIM)?,
            wv: ck.t2(&format!("{p}.attn1.to_v.weight"), HEADS * DH, DIM)?,
            ow: ck.t2(&format!("{p}.attn1.to_out.0.weight"), DIM, HEADS * DH)?,
            ob: ck.t1(&format!("{p}.attn1.to_out.0.bias"), DIM)?,
            n3w: ck.t1(&format!("{p}.norm3.weight"), DIM)?,
            n3b: ck.t1(&format!("{p}.norm3.bias"), DIM)?,
            geglu_w: ck.t2(&format!("{p}.ff.net.0.proj.weight"), INNER, DIM)?,
            geglu_b: ck.t1(&format!("{p}.ff.net.0.proj.bias"), INNER)?,
            ff_w: ck.t2(&format!("{p}.ff.net.2.weight"), DIM, INNER)?,
            ff_b: ck.t1(&format!("{p}.ff.net.2.bias"), DIM)?,
        })
    }

    /// x (C, T)
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let t = x.dim(1)?;
        let xt = x.transpose(0, 1)?.contiguous()?; // (T, C)
        let n = ln_c(x, &self.n1w, &self.n1b, 1e-5)?;
        let nt = n.transpose(0, 1)?.contiguous()?;
        let q = nt.matmul(&self.wq.t()?.contiguous()?)?.reshape((t, HEADS, DH))?.transpose(0, 1)?.contiguous()?;
        let k = nt.matmul(&self.wk.t()?.contiguous()?)?.reshape((t, HEADS, DH))?.transpose(0, 1)?.contiguous()?;
        let v = nt.matmul(&self.wv.t()?.contiguous()?)?.reshape((t, HEADS, DH))?.transpose(0, 1)?.contiguous()?;
        let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? / (DH as f64).sqrt())?;
        let m = scores.max_keepdim(D::Minus1)?;
        let e = scores.broadcast_sub(&m)?.exp()?;
        let s = e.sum_keepdim(D::Minus1)?;
        let att = e.broadcast_div(&s)?;
        let ctx = att.matmul(&v)?;
        let ctx = ctx.transpose(0, 1)?.contiguous()?.reshape((t, HEADS * DH))?;
        let o = ctx.matmul(&self.ow.t()?.contiguous()?)?.broadcast_add(&self.ob)?;
        let x2 = (xt + o)?;
        let n3 = {
            let mean = x2.mean_keepdim(D::Minus1)?;
            let xc = x2.broadcast_sub(&mean)?;
            let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
            let denom = (var + 1e-5)?.sqrt()?;
            xc.broadcast_div(&denom)?.broadcast_mul(&self.n3w)?.broadcast_add(&self.n3b)?
        };
        // act_fn "gelu": plain Linear(dim, 4*dim) -> GELU -> Linear(4*dim, dim)
        let proj = n3.matmul(&self.geglu_w.t()?.contiguous()?)?.broadcast_add(&self.geglu_b)?;
        let g = gelu(&proj)?;
        let f = g.matmul(&self.ff_w.t()?.contiguous()?)?.broadcast_add(&self.ff_b)?;
        let out = (x2 + f)?;
        Ok(out.transpose(0, 1)?.contiguous()?)
    }
}

pub struct Decoder {
    pub dump: Option<String>,
    down_res: Resnet,
    down_btb: Vec<Btb>,
    down_conv_w: Tensor, down_conv_b: Tensor,
    mid: Vec<(Resnet, Vec<Btb>)>,
    up_res: Resnet,
    up_btb: Vec<Btb>,
    up_conv_w: Tensor, up_conv_b: Tensor,
    fin1: Block1D,
    fin_w: Tensor, fin_b: Tensor,
    t1_w: Tensor, t1_b: Tensor,
    t2_w: Tensor, t2_b: Tensor,
    mixer_w: Tensor,
}

impl Decoder {
    pub fn load(ck: &Ckpt) -> Result<Self> {
        let p = "flow.decoder.estimator";
        let down_btb = (0..4)
            .map(|i| Btb::load(ck, &format!("{p}.down_blocks.0.1.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let mut mid = Vec::new();
        for i in 0..12 {
            let r = Resnet::load(ck, &format!("{p}.mid_blocks.{i}.0"), DIM, DIM)?;
            let b = (0..4)
                .map(|j| Btb::load(ck, &format!("{p}.mid_blocks.{i}.1.{j}")))
                .collect::<Result<Vec<_>>>()?;
            mid.push((r, b));
        }
        let up_btb = (0..4)
            .map(|i| Btb::load(ck, &format!("{p}.up_blocks.0.1.{i}")))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            dump: None,
            down_res: Resnet::load(ck, &format!("{p}.down_blocks.0.0"), 320, DIM)?,
            down_btb,
            down_conv_w: ck.t3(&format!("{p}.down_blocks.0.2.weight"), DIM, DIM, 3)?,
            down_conv_b: ck.t1(&format!("{p}.down_blocks.0.2.bias"), DIM)?,
            mid,
            up_res: Resnet::load(ck, &format!("{p}.up_blocks.0.0"), 2 * DIM, DIM)?,
            up_btb,
            up_conv_w: ck.t3(&format!("{p}.up_blocks.0.2.weight"), DIM, DIM, 3)?,
            up_conv_b: ck.t1(&format!("{p}.up_blocks.0.2.bias"), DIM)?,
            fin1: Block1D::load(ck, &format!("{p}.final_block"), DIM, DIM)?,
            fin_w: ck.t3(&format!("{p}.final_proj.weight"), 80, DIM, 1)?,
            fin_b: ck.t1(&format!("{p}.final_proj.bias"), 80)?,
            t1_w: ck.t2(&format!("{p}.time_mlp.linear_1.weight"), TE, 320)?,
            t1_b: ck.t1(&format!("{p}.time_mlp.linear_1.bias"), TE)?,
            t2_w: ck.t2(&format!("{p}.time_mlp.linear_2.weight"), TE, TE)?,
            t2_b: ck.t1(&format!("{p}.time_mlp.linear_2.bias"), TE)?,
            mixer_w: ck.t2(&format!("{p}.time_embed_mixer.weight"), TE, 2 * TE)?,
        })
    }

    fn save(&self, name: &str, t: &Tensor) -> Result<()> {
        if let Some(p) = &self.dump {
            std::fs::write(format!("{p}_{name}.f32"), crate::t3::f32_bytes(t)?)?;
        }
        Ok(())
    }

    fn temb(&self, v: f32) -> Result<Tensor> {
        // SinusoidalPosEmb(320) then the two-layer MLP
        let half = 160usize;
        let scale = 1000f32;
        let mut e = vec![0f32; 320];
        for i in 0..half {
            let div = (-(10000f64.ln()) / (half as f64 - 1.0) * i as f64).exp() as f32;
            e[i] = (scale * v * div).sin();
            e[half + i] = (scale * v * div).cos();
        }
        let x = Tensor::from_slice(&e, (1, 320), &Device::Cpu)?;
        let h = x.matmul(&self.t1_w.t()?.contiguous()?)?.broadcast_add(&self.t1_b)?;
        let s = ((h.neg()?.exp()? + 1.0)?).recip()?;
        let h = h.mul(&s)?;
        Ok(h.matmul(&self.t2_w.t()?.contiguous()?)?.broadcast_add(&self.t2_b)?)
    }

    pub fn mix(&self, t: f32, r: f32) -> Result<Tensor> {
        let et = self.temb(t)?;
        let er = self.temb(r)?;
        let cat = Tensor::cat(&[&et, &er], 1)?;
        Ok(cat.matmul(&self.mixer_w.t()?.contiguous()?)?)
    }

    /// x (80, T) noise, mu (80, T), cond (80, T), spks (80, 1)
    pub fn forward(&self, x: &Tensor, mu: &Tensor, cond: &Tensor, spks: &Tensor, t: f32, r: f32) -> Result<Tensor> {
        let tt = x.dim(1)?;
        let temb = self.mix(t, r)?;
        let spk = spks.broadcast_as((80, tt))?;
        let inp = Tensor::cat(&[x, mu, &spk, cond], 0)?;
        let mut h = self.down_res.forward(&inp, &temb)?;
        self.save("d0", &h)?;
        for (i, b) in self.down_btb.iter().enumerate() {
            h = b.forward(&h)?;
            self.save(&format!("d{}", i + 1), &h)?;
        }
        let skip = h.clone();
        h = conv_causal(&h, &self.down_conv_w, &self.down_conv_b)?;
        for (res, blocks) in &self.mid {
            h = res.forward(&h, &temb)?;
            for b in blocks {
                h = b.forward(&h)?;
            }
        }
        h = Tensor::cat(&[&h, &skip], 0)?;
        h = self.up_res.forward(&h, &temb)?;
        for b in &self.up_btb {
            h = b.forward(&h)?;
        }
        h = conv_causal(&h, &self.up_conv_w, &self.up_conv_b)?;
        h = self.fin1.forward(&h)?;
        Ok(conv_point(&h, &self.fin_w, &self.fin_b)?)
    }
}
