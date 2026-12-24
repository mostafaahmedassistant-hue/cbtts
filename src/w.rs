//! Safetensors loading with weight-norm folding.
use candle_core::{Device, Result, Tensor, D};
use std::collections::HashMap;

pub struct Weights {
    map: HashMap<String, Tensor>,
}

impl Weights {
    /// Load only the tensors whose name starts with one of `prefixes`
    /// (empty prefix list = everything).
    pub fn load(path: &str, prefixes: &[&str], dev: &Device) -> Result<Self> {
        let mm = unsafe { candle_core::safetensors::MmapedSafetensors::new(path)? };
        let names: Vec<String> = mm.tensors().iter().map(|(n, _)| n.clone()).collect();
        let mut map = HashMap::new();
        for name in names {
            if prefixes.is_empty() || prefixes.iter().any(|p| name.starts_with(p)) {
                map.insert(name.clone(), mm.load(&name, dev)?);
            }
        }
        Ok(Self { map })
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn has(&self, k: &str) -> bool {
        self.map.contains_key(k)
    }

    pub fn get(&self, k: &str) -> Result<Tensor> {
        match self.map.get(k) {
            Some(t) => Ok(t.clone()),
            None => candle_core::bail!("missing tensor {k}"),
        }
    }

    /// Weight of a module, folding `weight_norm` (parametrizations.weight.original0/1)
    /// into a plain weight tensor when present.
    pub fn w(&self, base: &str) -> Result<Tensor> {
        let g = format!("{base}.parametrizations.weight.original0");
        if self.has(&g) {
            let g = self.get(&g)?;
            let v = self.get(&format!("{base}.parametrizations.weight.original1"))?;
            let dims = v.dims().to_vec();
            let o = dims[0];
            let flat = v.reshape((o, v.elem_count() / o))?;
            let norm = flat.sqr()?.sum(D::Minus1)?.sqrt()?; // (o,)
            let norm = norm.reshape((o, 1, 1))?;
            let vv = v.broadcast_div(&norm)?;
            let g = g.reshape((o, 1, 1))?;
            Ok(g.broadcast_mul(&vv)?)
        } else {
            self.get(&format!("{base}.weight"))
        }
    }

    pub fn b(&self, base: &str) -> Result<Option<Tensor>> {
        let k = format!("{base}.bias");
        if self.has(&k) {
            Ok(Some(self.get(&k)?))
        } else {
            Ok(None)
        }
    }

    pub fn lin(&self, base: &str) -> Result<crate::ops::Lin> {
        crate::ops::Lin::new(self.w(base)?, self.b(base)?)
    }

    pub fn conv(&self, base: &str, pad: usize, stride: usize, dilation: usize) -> Result<crate::ops::Conv> {
        Ok(crate::ops::Conv::sym(self.w(base)?, self.b(base)?, pad, stride, dilation))
    }

    pub fn conv_asym(
        &self,
        base: &str,
        pad_l: usize,
        pad_r: usize,
        stride: usize,
        dilation: usize,
    ) -> Result<crate::ops::Conv> {
        Ok(crate::ops::Conv::new(self.w(base)?, self.b(base)?, pad_l, pad_r, stride, dilation))
    }

    pub fn convt(&self, base: &str, stride: usize, padding: usize) -> Result<crate::ops::ConvT> {
        Ok(crate::ops::ConvT::new(self.w(base)?, self.b(base)?, stride, padding))
    }

    pub fn ln(&self, base: &str, eps: f32) -> Result<crate::ops::LayerNorm> {
        Ok(crate::ops::LayerNorm::new(
            self.get(&format!("{base}.weight"))?,
            self.get(&format!("{base}.bias"))?,
            eps,
        ))
    }
}
