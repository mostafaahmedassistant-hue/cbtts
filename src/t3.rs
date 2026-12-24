// T3 (token-to-token) backbone: GPT-2 style transformer, 12 layers, 768 wide.
// Weights are memory-mapped; every step re-reads the pages it needs.
use crate::safet::Ckpt;
use anyhow::Result;
use candle_core::{DType, Device, Tensor, D};

fn ln(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let denom = (var + 1e-5)?.sqrt()?;
    let n = xc.broadcast_div(&denom)?;
    Ok(n.broadcast_mul(w)?.broadcast_add(b)?)
}

fn softmax(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    let s = e.sum_keepdim(D::Minus1)?;
    Ok(e.broadcast_div(&s)?)
}

fn gelu_new(x: &Tensor) -> Result<Tensor> {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
    let x3 = x.mul(x)?.mul(x)?;
    let inner = (x + (x3 * 0.044715)?)?.affine(0.7978845608028654, 0.0)?;
    let t = inner.tanh()?;
    Ok(((t + 1.0)? * 0.5)?.mul(x)?)
}

pub struct Layer {
    ln1_w: Tensor,
    ln1_b: Tensor,
    wqkv: Tensor,
    bqkv: Tensor,
    wproj: Tensor,
    bproj: Tensor,
    ln2_w: Tensor,
    ln2_b: Tensor,
    wfc: Tensor,
    bfc: Tensor,
    wproj2: Tensor,
    bproj2: Tensor,
}

pub struct Cache {
    pub k: Option<Tensor>,
    pub v: Option<Tensor>,
}

impl Layer {
    fn load(ck: &Ckpt, i: usize, c: usize) -> Result<Self> {
        let p = format!("tfmr.h.{i}.");
        Ok(Self {
            ln1_w: ck.t1(&format!("{p}ln_1.weight"), c)?,
            ln1_b: ck.t1(&format!("{p}ln_1.bias"), c)?,
            wqkv: ck.t2(&format!("{p}attn.c_attn.weight"), c, 3 * c)?,
            bqkv: ck.t1(&format!("{p}attn.c_attn.bias"), 3 * c)?,
            wproj: ck.t2(&format!("{p}attn.c_proj.weight"), c, c)?,
            bproj: ck.t1(&format!("{p}attn.c_proj.bias"), c)?,
            ln2_w: ck.t1(&format!("{p}ln_2.weight"), c)?,
            ln2_b: ck.t1(&format!("{p}ln_2.bias"), c)?,
            wfc: ck.t2(&format!("{p}mlp.c_fc.weight"), c, 4 * c)?,
            bfc: ck.t1(&format!("{p}mlp.c_fc.bias"), 4 * c)?,
            wproj2: ck.t2(&format!("{p}mlp.c_proj.weight"), 4 * c, c)?,
            bproj2: ck.t1(&format!("{p}mlp.c_proj.bias"), c)?,
        })
    }

    /// x: (T, C). cache: filled on prefill, extended on decode.
    fn forward(&self, x: &Tensor, cache: &mut Cache, n_head: usize, offset: usize) -> Result<Tensor> {
        let (t, c) = x.dims2()?;
        let hd = c / n_head;
        let a = ln(x, &self.ln1_w, &self.ln1_b)?;
        let qkv = a.matmul(&self.wqkv)?;
        let qkv = qkv.broadcast_add(&self.bqkv)?;
        let q = qkv.narrow(1, 0, c)?;
        let k = qkv.narrow(1, c, c)?;
        let v = qkv.narrow(1, 2 * c, c)?;
        let to_heads = |x: &Tensor| -> Result<Tensor> {
            Ok(x.reshape((t, n_head, hd))?.transpose(0, 1)?.contiguous()?)
        };
        let q = to_heads(&q)?;
        let k = to_heads(&k)?;
        let v = to_heads(&v)?;
        let (k, v) = match (&cache.k, &cache.v) {
            (Some(pk), Some(pv)) => (Tensor::cat(&[pk, &k], 1)?, Tensor::cat(&[pv, &v], 1)?),
            _ => (k, v),
        };
        cache.k = Some(k.clone());
        cache.v = Some(v.clone());
        let s = k.dim(1)?;
        let att = q.matmul(&k.transpose(1, 2)?.contiguous()?)?;
        let att = (att / (hd as f64).sqrt())?;
        let att = if t > 1 {
            let mut mask = vec![f32::NEG_INFINITY; t * s];
            for i in 0..t {
                for j in 0..=offset + i {
                    if j < s {
                        mask[i * s + j] = 0.0;
                    }
                }
            }
            let m = Tensor::from_slice(&mask, (t, s), &Device::Cpu)?.unsqueeze(0)?;
            att.broadcast_add(&m)?
        } else {
            att
        };
        let att = softmax(&att)?;
        let out = att.matmul(&v.contiguous()?)?;
        let out = out.transpose(0, 1)?.contiguous()?.reshape((t, c))?;
        let h = (x + out.matmul(&self.wproj)?.broadcast_add(&self.bproj)?)?;
        let m = ln(&h, &self.ln2_w, &self.ln2_b)?;
        let f = gelu_new(&(m.matmul(&self.wfc)?.broadcast_add(&self.bfc)?))?;
        let f = f.matmul(&self.wproj2)?.broadcast_add(&self.bproj2)?;
        Ok((h + f)?)
    }
}

pub struct T3 {
    pub layers: Vec<Layer>,
    pub n_head: usize,
    pub n_embd: usize,
    wpe: Tensor,
    lnf_w: Tensor,
    lnf_b: Tensor,
    text_emb: Tensor,
    speech_emb: Tensor,
    speech_head_w: Tensor,
    speech_head_b: Tensor,
    spkr_w: Tensor,
    spkr_b: Tensor,
}

impl T3 {
    pub fn load(path: &str) -> Result<Self> {
        let ck = Ckpt::open(path)?;
        let n_layer = ck.count_blocks("tfmr.h.");
        let c = 768usize;
        let n_head = 12usize;
        let mut layers = Vec::new();
        for i in 0..n_layer {
            layers.push(Layer::load(&ck, i, c)?);
        }
        Ok(Self {
            wpe: ck.t2("tfmr.wpe.weight", 8196, c)?,
            lnf_w: ck.t1("tfmr.ln_f.weight", c)?,
            lnf_b: ck.t1("tfmr.ln_f.bias", c)?,
            text_emb: ck.t2("text_emb.weight", 50276, c)?,
            speech_emb: ck.t2("speech_emb.weight", 6563, c)?,
            speech_head_w: ck.t2("speech_head.weight", 6563, c)?,
            speech_head_b: ck.t1("speech_head.bias", 6563)?,
            spkr_w: ck.t2("cond_enc.spkr_enc.weight", c, 256)?,
            spkr_b: ck.t1("cond_enc.spkr_enc.bias", c)?,
            layers,
            n_head,
            n_embd: c,
        })
    }

    pub fn embed_text(&self, ids: &[i64]) -> Result<Tensor> {
        Ok(self.text_emb.index_select(&crate::safet::ids_to_tensor(ids)?, 0)?)
    }

    pub fn embed_speech(&self, ids: &[i64]) -> Result<Tensor> {
        Ok(self.speech_emb.index_select(&crate::safet::ids_to_tensor(ids)?, 0)?)
    }

    pub fn speaker_embed(&self, spkr: &Tensor) -> Result<Tensor> {
        Ok(spkr.matmul(&self.spkr_w.t()?.contiguous()?)?.broadcast_add(&self.spkr_b)?)
    }

    pub fn prefill(&self, x: &Tensor, caches: &mut [Cache]) -> Result<Tensor> {
        let mut h = x.clone();
        for (i, l) in self.layers.iter().enumerate() {
            h = l.forward(&h, &mut caches[i], self.n_head, 0)?;
        }
        Ok(ln(&h, &self.lnf_w, &self.lnf_b)?)
    }

    pub fn step(&self, x: &Tensor, caches: &mut [Cache], offset: usize) -> Result<Tensor> {
        let mut h = x.clone();
        for (i, l) in self.layers.iter().enumerate() {
            h = l.forward(&h, &mut caches[i], self.n_head, offset)?;
        }
        Ok(ln(&h, &self.lnf_w, &self.lnf_b)?)
    }

    pub fn speech_logits(&self, h: &Tensor) -> Result<Tensor> {
        Ok(h.matmul(&self.speech_head_w.t()?.contiguous()?)?.broadcast_add(&self.speech_head_b)?)
    }

    pub fn pos_emb(&self, start: usize, len: usize) -> Result<Tensor> {
        let pos: Vec<i64> = (start..start + len).map(|v| v as i64).collect();
        Ok(self.wpe.index_select(&crate::safet::ids_to_tensor(&pos)?, 0)?)
    }

    pub fn make_caches(&self) -> Vec<Cache> {
        (0..self.layers.len()).map(|_| Cache { k: None, v: None }).collect()
    }
}

pub fn f32_bytes(t: &Tensor) -> Result<Vec<u8>> {
    let v: Vec<f32> = t.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?;
    Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
}

pub fn f32_of(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
}
