//! CausalConditionalCFM + ConditionalDecoder (meanflow), ported from
//! chatterbox/models/s3gen/{flow.py,flow_matching.py,decoder.py,matcha/*}
use crate::w::Weights;
use crate::ops::*;
use candle_core::{Device, Result, Tensor, D};

const TIME_DIM: usize = 320; // in_channels
const CH: usize = 256; // channels[0]
const TIME_EMB: usize = CH * 4; // 1024
const N_HEADS: usize = 8;
const D_HEAD: usize = 64;

pub struct TransformerBlock {
    norm1: LayerNorm,
    attn: Mha,
    norm3: LayerNorm,
    ff1: Lin,
    ff2: Lin,
}

impl TransformerBlock {
    pub fn load(w: &Weights, base: &str) -> Result<Self> {
        Ok(Self {
            norm1: w.ln(&format!("{base}.norm1"), 1e-5)?,
            attn: Mha {
                q: w.lin(&format!("{base}.attn1.to_q"))?,
                k: w.lin(&format!("{base}.attn1.to_k"))?,
                v: w.lin(&format!("{base}.attn1.to_v"))?,
                out: w.lin(&format!("{base}.attn1.to_out.0"))?,
                heads: N_HEADS,
                dim_head: D_HEAD,
            },
            norm3: w.ln(&format!("{base}.norm3"), 1e-5)?,
            ff1: w.lin(&format!("{base}.ff.net.0.proj"))?,
            ff2: w.lin(&format!("{base}.ff.net.2"))?,
        })
    }

    pub fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let xn = self.norm1.fwd(x)?;
        let x = (x + self.attn.fwd(&xn)?)?;
        let xn = self.norm3.fwd(&x)?;
        let ff = self.ff2.fwd(&gelu(&self.ff1.fwd(&xn)?)?)?;
        x + ff
    }
}

pub struct ResnetBlock {
    mlp: Lin,
    b1_conv: Conv,
    b1_ln: LayerNorm,
    b2_conv: Conv,
    b2_ln: LayerNorm,
    res_conv: Conv,
}

impl ResnetBlock {
    pub fn load(w: &Weights, base: &str) -> Result<Self> {
        Ok(Self {
            mlp: w.lin(&format!("{base}.mlp.1"))?,
            b1_conv: w.conv_asym(&format!("{base}.block1.block.0"), 2, 0, 1, 1)?,
            b1_ln: w.ln(&format!("{base}.block1.block.2"), 1e-5)?,
            b2_conv: w.conv_asym(&format!("{base}.block2.block.0"), 2, 0, 1, 1)?,
            b2_ln: w.ln(&format!("{base}.block2.block.2"), 1e-5)?,
            res_conv: w.conv(&format!("{base}.res_conv"), 0, 1, 1)?,
        })
    }

    fn block(&self, conv: &Conv, ln: &LayerNorm, x: &Tensor) -> Result<Tensor> {
        mish(&ln_channels(ln, &conv.fwd(x)?)?)
    }

    pub fn fwd(&self, x: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let mut h = self.block(&self.b1_conv, &self.b1_ln, x)?;
        let m = self.mlp.fwd(&mish(&temb.reshape((1, TIME_EMB))?)?)?.reshape((CH, 1))?;
        h = h.broadcast_add(&m)?;
        h = self.block(&self.b2_conv, &self.b2_ln, &h)?;
        h + self.res_conv.fwd(x)?
    }
}

pub struct Estimator {
    time_lin1: Lin,
    time_lin2: Lin,
    mixer: Lin,
    down_res: ResnetBlock,
    down_blocks: Vec<TransformerBlock>,
    down_conv: Conv,
    mid_res: Vec<ResnetBlock>,
    mid_blocks: Vec<Vec<TransformerBlock>>,
    up_res: ResnetBlock,
    up_blocks: Vec<TransformerBlock>,
    up_conv: Conv,
    final_conv: Conv,
    final_ln: LayerNorm,
    final_proj: Conv,
}

fn sinusoidal(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let step = (10000f64).ln() / (half as f64 - 1.0);
    let mut v = vec![0.0f32; dim];
    for j in 0..half {
        let e = (-(step * j as f64)).exp();
        let a = 1000.0 * (t as f64) * e;
        v[j] = a.sin() as f32;
        v[half + j] = a.cos() as f32;
    }
    v
}

impl Estimator {
    pub fn load(w: &Weights, base: &str) -> Result<Self> {
        let mut down_blocks = Vec::new();
        for i in 0..4 {
            down_blocks.push(TransformerBlock::load(w, &format!("{base}.down_blocks.0.1.{i}"))?);
        }
        let mut mid_res = Vec::new();
        let mut mid_blocks = Vec::new();
        for m in 0..12 {
            mid_res.push(ResnetBlock::load(w, &format!("{base}.mid_blocks.{m}.0"))?);
            let mut bs = Vec::new();
            for i in 0..4 {
                bs.push(TransformerBlock::load(w, &format!("{base}.mid_blocks.{m}.1.{i}"))?);
            }
            mid_blocks.push(bs);
        }
        let mut up_blocks = Vec::new();
        for i in 0..4 {
            up_blocks.push(TransformerBlock::load(w, &format!("{base}.up_blocks.0.1.{i}"))?);
        }
        Ok(Self {
            time_lin1: w.lin(&format!("{base}.time_mlp.linear_1"))?,
            time_lin2: w.lin(&format!("{base}.time_mlp.linear_2"))?,
            mixer: w.lin(&format!("{base}.time_embed_mixer"))?,
            down_res: ResnetBlock::load(w, &format!("{base}.down_blocks.0.0"))?,
            down_blocks,
            down_conv: w.conv_asym(&format!("{base}.down_blocks.0.2"), 2, 0, 1, 1)?,
            mid_res,
            mid_blocks,
            up_res: ResnetBlock::load(w, &format!("{base}.up_blocks.0.0"))?,
            up_blocks,
            up_conv: w.conv_asym(&format!("{base}.up_blocks.0.2"), 2, 0, 1, 1)?,
            final_conv: w.conv_asym(&format!("{base}.final_block.block.0"), 2, 0, 1, 1)?,
            final_ln: w.ln(&format!("{base}.final_block.block.2"), 1e-5)?,
            final_proj: w.conv(&format!("{base}.final_proj"), 0, 1, 1)?,
        })
    }

    fn temb(&self, t: f32, r: f32, dev: &Device) -> Result<Tensor> {
        let et = Tensor::from_vec(sinusoidal(t, TIME_DIM), (1, TIME_DIM), dev)?;
        let er = Tensor::from_vec(sinusoidal(r, TIME_DIM), (1, TIME_DIM), dev)?;
        let et = self.time_lin2.fwd(&silu(&self.time_lin1.fwd(&et)?)?)?;
        let er = self.time_lin2.fwd(&silu(&self.time_lin1.fwd(&er)?)?)?;
        let cat = Tensor::cat(&[&et, &er], D::Minus1)?;
        let m = self.mixer.fwd(&cat)?;
        m.reshape((TIME_EMB,))
    }

    fn run_blocks(&self, blocks: &[TransformerBlock], x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for b in blocks {
            x = b.fwd(&x)?;
        }
        Ok(x)
    }

    /// x, mu, cond: (80, T); spks: (80,)
    pub fn fwd(&self, x: &Tensor, mu: &Tensor, spks: &Tensor, cond: &Tensor, t: f32, r: f32) -> Result<Tensor> {
        let dev = x.device();
        let temb = self.temb(t, r, dev)?;
        let tl = x.dim(1)?;
        let sp = spks.reshape((80, 1))?.broadcast_as((80, tl))?;
        let mut h = Tensor::cat(&[x, mu, &sp, cond], 0)?; // (320, T)
        // down
        h = self.down_res.fwd(&h, &temb)?;
        let mut hb = h.t()?.contiguous()?;
        hb = self.run_blocks(&self.down_blocks, &hb)?;
        h = hb.t()?.contiguous()?;
        let skip = h.clone();
        h = self.down_conv.fwd(&h)?;
        // mid
        for (res, blocks) in self.mid_res.iter().zip(self.mid_blocks.iter()) {
            h = res.fwd(&h, &temb)?;
            let mut hb = h.t()?.contiguous()?;
            hb = self.run_blocks(blocks, &hb)?;
            h = hb.t()?.contiguous()?;
        }
        // up
        h = Tensor::cat(&[&h, &skip], 0)?;
        h = self.up_res.fwd(&h, &temb)?;
        let mut hb = h.t()?.contiguous()?;
        hb = self.run_blocks(&self.up_blocks, &hb)?;
        h = hb.t()?.contiguous()?;
        h = self.up_conv.fwd(&h)?;
        h = mish(&ln_channels(&self.final_ln, &self.final_conv.fwd(&h)?)?)?;
        self.final_proj.fwd(&h)
    }
}

/// meanflow euler integration with n_timesteps = 2 (t_span = 0, 0.5, 1)
pub fn euler(est: &Estimator, x0: &Tensor, mu: &Tensor, spks: &Tensor, cond: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
    // meanflow inference in the reference is basic_euler: t_span = linspace(0, 1, 3) with NO cosine
    // schedule and NO classifier-free guidance (the distilled model was trained on CFG outputs).
    let mut x = x0.clone();
    let mut steps = Vec::new();
    let span = [0.0f32, 0.5, 1.0];
    for i in 0..2 {
        let (t, r) = (span[i], span[i + 1]);
        let d = est.fwd(&x, mu, spks, cond, t, r)?;
        steps.push(d.clone());
        x = (&x + &(d * ((r - t) as f64))?)?;
    }
    Ok((x, steps))
}
