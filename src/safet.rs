// Memory-mapped safetensors access. Nothing is copied until an op touches it,
// so an 870 MB checkpoint runs on a small box: the pages are file-backed and
// the kernel can drop them between steps.
use anyhow::{anyhow, Result};
use candle_core::{safetensors::MmapedSafetensors, DType, Device, Tensor};
use std::collections::HashMap;

pub struct Ckpt {
    m: MmapedSafetensors,
    dev: Device,
    shapes: HashMap<String, Vec<usize>>,
}

impl Ckpt {
    pub fn open(path: &str) -> Result<Self> {
        let m = unsafe { MmapedSafetensors::new(path)? };
        let mut shapes = HashMap::new();
        for (name, view) in m.tensors() {
            shapes.insert(name, view.shape().to_vec());
        }
        Ok(Self { m, dev: Device::Cpu, shapes })
    }

    pub fn has(&self, name: &str) -> bool {
        self.shapes.contains_key(name)
    }

    fn check(&self, name: &str, want: &[usize]) -> Result<()> {
        let got = self
            .shapes
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor {name}"))?;
        if got.as_slice() != want {
            return Err(anyhow!("{name}: expected {want:?}, found {got:?}"));
        }
        Ok(())
    }

    fn load(&self, name: &str) -> Result<Tensor> {
        let t = self.m.load(name, &self.dev)?;
        if t.dtype() == DType::F32 {
            Ok(t)
        } else {
            Ok(t.to_dtype(DType::F32)?)
        }
    }

    pub fn t1(&self, name: &str, a: usize) -> Result<Tensor> {
        self.check(name, &[a])?;
        self.load(name)
    }

    pub fn t2(&self, name: &str, a: usize, b: usize) -> Result<Tensor> {
        self.check(name, &[a, b])?;
        self.load(name)
    }

    pub fn t3(&self, name: &str, a: usize, b: usize, c: usize) -> Result<Tensor> {
        self.check(name, &[a, b, c])?;
        self.load(name)
    }

    /// number of transformer blocks found under a prefix like "tfmr.h."
    pub fn count_blocks(&self, prefix: &str) -> usize {
        let mut n = 0;
        while self.has(&format!("{prefix}{n}.ln_1.weight")) {
            n += 1;
        }
        n
    }
}

pub fn ids_to_tensor(ids: &[i64]) -> Result<Tensor> {
    let u: Vec<u32> = ids.iter().map(|&v| v as u32).collect();
    Ok(Tensor::new(&u[..], &Device::Cpu)?)
}
