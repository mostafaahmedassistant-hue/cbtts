// S3Gen flow encoder: UpsampleConformerEncoder (ESPnet rel-pos, 6 + 4 layers).
// Weights are memory-mapped from s3gen_meanflow.safetensors.
use crate::safet::Ckpt;
use anyhow::Result;
use candle_core::{Device, Tensor, D};

const C: usize = 512;
const H: usize = 8;
const DK: usize = 64;

fn ln(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let denom = (var + eps)?.sqrt()?;
    let n = xc.broadcast_div(&denom)?;
    Ok(n.broadcast_mul(w)?.broadcast_add(b)?)
}

fn softmax(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    let s = e.sum_keepdim(D::Minus1)?;
    Ok(e.broadcast_div(&s)?)
}

fn silu(x: &Tensor) -> Result<Tensor> {
    let s = ((x.neg()?.exp()? + 1.0)?).recip()?;
    Ok(x.mul(&s)?)
}

fn linear(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(x.matmul(&w.t()?.contiguous()?)?.broadcast_add(b)?)
}

fn conv1d_pad(x: &Tensor, w: &Tensor, b: &Tensor, pad_left: usize, pad_right: usize) -> Result<Tensor> {
    let (c, t) = x.dims2()?;
    let o = w.dim(0)?;
    let k = w.dim(2)?;
    let padded = if pad_left > 0 || pad_right > 0 {
        let zl = Tensor::zeros((c, pad_left), x.dtype(), &Device::Cpu)?;
        let zr = Tensor::zeros((c, pad_right), x.dtype(), &Device::Cpu)?;
        Tensor::cat(&[&zl, x, &zr], 1)?
    } else {
        x.clone()
    };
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
    if b.dim(0)? > 0 {
        out = out.broadcast_add(&b.reshape((o, 1))?)?;
    }
    Ok(out)
}

fn conv1d_seq(x: &Tensor, w: &Tensor, b: &Tensor, pad_left: usize, pad_right: usize) -> Result<Tensor> {
    let xt = x.transpose(0, 1)?.contiguous()?;
    let y = conv1d_pad(&xt, w, b, pad_left, pad_right)?;
    Ok(y.transpose(0, 1)?.contiguous()?)
}

fn write_row(v: &mut [f32], off: usize, p: f32) {
    for i in 0..C / 2 {
        let div = (-(10000f64.ln()) / C as f64 * (2 * i) as f64).exp() as f32;
        let arg = p * div;
        v[off + 2 * i] = arg.sin();
        v[off + 2 * i + 1] = arg.cos();
    }
}

/// ESPnet relative table: flipped positives then negatives, length 2t-1.
fn pos_table(t: usize) -> Result<Tensor> {
    let s = 2 * t - 1;
    let mut v = vec![0f32; s * C];
    for i in 0..t {
        write_row(&mut v, i * C, (t - 1 - i) as f32);
    }
    for i in 0..t - 1 {
        write_row(&mut v, (t + i) * C, -((i + 1) as f32));
    }
    Ok(Tensor::from_slice(&v, (s, C), &Device::Cpu)?)
}

/// torch's rel_shift on a (t, 2t-1) matrix.
fn rel_shift(bd: &[f32], t: usize) -> Vec<f32> {
    let s = 2 * t - 1;
    let mut m = vec![0f32; t * (s + 1)]; // (t, 2t) with a zero column in front
    for i in 0..t {
        for j in 0..s {
            m[i * (s + 1) + j + 1] = bd[i * s + j];
        }
    }
    // view (s+1, t), drop the first row, view (t, s), keep the first t columns
    let mut out = vec![0f32; t * t];
    for a in 0..t {
        for c in 0..t {
            out[a * t + c] = m[a * s + c + t];
        }
    }
    out
}

struct Attn {
    wq: Tensor, bq: Tensor,
    wk: Tensor, bk: Tensor,
    wv: Tensor, bv: Tensor,
    wo: Tensor, bo: Tensor,
    wp: Tensor,
    bu: Tensor,
    bvv: Tensor,
}

struct Layer {
    norm_mha_w: Tensor, norm_mha_b: Tensor,
    norm_ff_w: Tensor, norm_ff_b: Tensor,
    attn: Attn,
    w1: Tensor, b1: Tensor,
    w2: Tensor, b2: Tensor,
}

impl Layer {
    fn load(ck: &Ckpt, p: &str) -> Result<Self> {
        let a = format!("{p}.self_attn.");
        Ok(Self {
            norm_mha_w: ck.t1(&format!("{p}.norm_mha.weight"), C)?,
            norm_mha_b: ck.t1(&format!("{p}.norm_mha.bias"), C)?,
            norm_ff_w: ck.t1(&format!("{p}.norm_ff.weight"), C)?,
            norm_ff_b: ck.t1(&format!("{p}.norm_ff.bias"), C)?,
            attn: Attn {
                wq: ck.t2(&format!("{a}linear_q.weight"), C, C)?,
                bq: ck.t1(&format!("{a}linear_q.bias"), C)?,
                wk: ck.t2(&format!("{a}linear_k.weight"), C, C)?,
                bk: ck.t1(&format!("{a}linear_k.bias"), C)?,
                wv: ck.t2(&format!("{a}linear_v.weight"), C, C)?,
                bv: ck.t1(&format!("{a}linear_v.bias"), C)?,
                wo: ck.t2(&format!("{a}linear_out.weight"), C, C)?,
                bo: ck.t1(&format!("{a}linear_out.bias"), C)?,
                wp: ck.t2(&format!("{a}linear_pos.weight"), C, C)?,
                bu: ck.t2(&format!("{a}pos_bias_u"), H, DK)?,
                bvv: ck.t2(&format!("{a}pos_bias_v"), H, DK)?,
            },
            w1: ck.t2(&format!("{p}.feed_forward.w_1.weight"), 2048, C)?,
            b1: ck.t1(&format!("{p}.feed_forward.w_1.bias"), 2048)?,
            w2: ck.t2(&format!("{p}.feed_forward.w_2.weight"), C, 2048)?,
            b2: ck.t1(&format!("{p}.feed_forward.w_2.bias"), C)?,
        })
    }

    fn forward(&self, x: &Tensor, pos: &Tensor) -> Result<Tensor> {
        let t = x.dim(0)?;
        let xn = ln(x, &self.norm_mha_w, &self.norm_mha_b, 1e-12)?;
        let q = linear(&xn, &self.attn.wq, &self.attn.bq)?
            .reshape((t, H, DK))?.transpose(0, 1)?.contiguous()?;
        let k = linear(&xn, &self.attn.wk, &self.attn.bk)?
            .reshape((t, H, DK))?.transpose(0, 1)?.contiguous()?;
        let v = linear(&xn, &self.attn.wv, &self.attn.bv)?
            .reshape((t, H, DK))?.transpose(0, 1)?.contiguous()?;
        let sp = pos.dim(0)?;
        let p = pos.matmul(&self.attn.wp.t()?.contiguous()?)?
            .reshape((sp, H, DK))?.transpose(0, 1)?.contiguous()?;
        let bu = self.attn.bu.reshape((H, 1, DK))?;
        let bvv = self.attn.bvv.reshape((H, 1, DK))?;
        let qu = q.broadcast_add(&bu)?;
        let qv = q.broadcast_add(&bvv)?;
        let ac = qu.matmul(&k.transpose(1, 2)?.contiguous()?)?;
        let bd = qv.matmul(&p.transpose(1, 2)?.contiguous()?)?;
        // rel_shift, per head
        let bd_v = bd.flatten_all()?.to_vec1::<f32>()?;
        let mut shifted = vec![0f32; H * t * t];
        for h in 0..H {
            let src = &bd_v[h * t * sp..(h + 1) * t * sp];
            let dst = rel_shift(src, t);
            shifted[h * t * t..(h + 1) * t * t].copy_from_slice(&dst);
        }
        let bd = Tensor::from_slice(&shifted, (H, t, t), &Device::Cpu)?;
        let scores = ((ac + bd)? / (DK as f64).sqrt())?;
        let att = softmax(&scores)?;
        let ctx = att.matmul(&v)?;
        let ctx = ctx.transpose(0, 1)?.contiguous()?.reshape((t, C))?;
        let o = linear(&ctx, &self.attn.wo, &self.attn.bo)?;
        let x = (x + o)?;
        let xn = ln(&x, &self.norm_ff_w, &self.norm_ff_b, 1e-12)?;
        let h = silu(&linear(&xn, &self.w1, &self.b1)?)?;
        let f = linear(&h, &self.w2, &self.b2)?;
        Ok((x + f)?)
    }
}

pub struct Encoder {
    pub dump: Option<String>,
    in_w: Tensor, in_b: Tensor, in_ln_w: Tensor, in_ln_b: Tensor,
    pre1_w: Tensor, pre1_b: Tensor, pre2_w: Tensor, pre2_b: Tensor,
    layers: Vec<Layer>,
    up_w: Tensor, up_b: Tensor,
    upin_w: Tensor, upin_b: Tensor, upin_ln_w: Tensor, upin_ln_b: Tensor,
    up_layers: Vec<Layer>,
    after_w: Tensor, after_b: Tensor,
}

impl Encoder {
    pub fn load(ck: &Ckpt) -> Result<Self> {
        let p = "flow.encoder";
        let mut layers = Vec::new();
        let mut i = 0;
        while ck.has(&format!("{p}.encoders.{i}.norm_mha.weight")) {
            layers.push(Layer::load(ck, &format!("{p}.encoders.{i}"))?);
            i += 1;
        }
        let mut up_layers = Vec::new();
        let mut j = 0;
        while ck.has(&format!("{p}.up_encoders.{j}.norm_mha.weight")) {
            up_layers.push(Layer::load(ck, &format!("{p}.up_encoders.{j}"))?);
            j += 1;
        }
        Ok(Self {
            dump: None,
            in_w: ck.t2(&format!("{p}.embed.out.0.weight"), C, C)?,
            in_b: ck.t1(&format!("{p}.embed.out.0.bias"), C)?,
            in_ln_w: ck.t1(&format!("{p}.embed.out.1.weight"), C)?,
            in_ln_b: ck.t1(&format!("{p}.embed.out.1.bias"), C)?,
            pre1_w: ck.t3(&format!("{p}.pre_lookahead_layer.conv1.weight"), C, C, 4)?,
            pre1_b: ck.t1(&format!("{p}.pre_lookahead_layer.conv1.bias"), C)?,
            pre2_w: ck.t3(&format!("{p}.pre_lookahead_layer.conv2.weight"), C, C, 3)?,
            pre2_b: ck.t1(&format!("{p}.pre_lookahead_layer.conv2.bias"), C)?,
            layers,
            up_w: ck.t3(&format!("{p}.up_layer.conv.weight"), C, C, 5)?,
            up_b: ck.t1(&format!("{p}.up_layer.conv.bias"), C)?,
            upin_w: ck.t2(&format!("{p}.up_embed.out.0.weight"), C, C)?,
            upin_b: ck.t1(&format!("{p}.up_embed.out.0.bias"), C)?,
            upin_ln_w: ck.t1(&format!("{p}.up_embed.out.1.weight"), C)?,
            upin_ln_b: ck.t1(&format!("{p}.up_embed.out.1.bias"), C)?,
            up_layers,
            after_w: ck.t1(&format!("{p}.after_norm.weight"), C)?,
            after_b: ck.t1(&format!("{p}.after_norm.bias"), C)?,
        })
    }

    fn save(&self, name: &str, t: &Tensor) -> Result<()> {
        if let Some(p) = &self.dump {
            std::fs::write(format!("{p}_{name}.f32"), crate::t3::f32_bytes(t)?)?;
        }
        Ok(())
    }

    fn embed(&self, x: &Tensor, w: &Tensor, b: &Tensor, lnw: &Tensor, lnb: &Tensor) -> Result<Tensor> {
        let x = linear(x, w, b)?;
        let x = ln(&x, lnw, lnb, 1e-5)?;
        Ok((x * (C as f64).sqrt())?)
    }

    /// token embeddings (T, 512) -> encoder output (2T, 512)
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let t = x.dim(0)?;
        let mut h = self.embed(x, &self.in_w, &self.in_b, &self.in_ln_w, &self.in_ln_b)?;
        self.save("00_emb", &h)?;
        let pos = pos_table(t)?;
        self.save("00_pos", &pos)?;
        let p1 = conv1d_seq(&h, &self.pre1_w, &self.pre1_b, 0, 3)?;
        let small = (p1.clone() * 0.01)?;
        let p1 = p1.maximum(&small)?;
        let p2 = conv1d_seq(&p1, &self.pre2_w, &self.pre2_b, 2, 0)?;
        h = (&h + &p2)?;
        self.save("01_pre", &h)?;
        for (i, l) in self.layers.iter().enumerate() {
            h = l.forward(&h, &pos)?;
            self.save(&format!("02_l{i}"), &h)?;
        }
        let idx: Vec<u32> = (0..t as u32).flat_map(|i| [i, i]).collect();
        let idx = Tensor::new(&idx[..], &Device::Cpu)?;
        let up = h.index_select(&idx, 0)?;
        let up = conv1d_seq(&up, &self.up_w, &self.up_b, 4, 0)?;
        self.save("04_up", &up)?;
        let t2 = up.dim(0)?;
        let pos2 = pos_table(t2)?;
        let mut h = self.embed(&up, &self.upin_w, &self.upin_b, &self.upin_ln_w, &self.upin_ln_b)?;
        self.save("05_upemb", &h)?;
        for (i, l) in self.up_layers.iter().enumerate() {
            h = l.forward(&h, &pos2)?;
            self.save(&format!("06_u{i}"), &h)?;
        }
        Ok(ln(&h, &self.after_w, &self.after_b, 1e-5)?)
    }
}
