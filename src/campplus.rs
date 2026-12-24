//! CAMPPlus speaker encoder (3D-Speaker / FunASR x-vector, as vendored in chatterbox s3gen/xvector.py).
//! FCM head (conv2d + residual blocks) -> dense TDNN blocks with CAM layers -> stats pooling -> 192-d.
use crate::st::Tensors;

const BN_EPS: f32 = 1e-5;

fn conv2d(
    x: &[f32], cin: usize, h: usize, wd: usize,
    wgt: &[f32], cout: usize, kh: usize, kw: usize,
    sh: usize, sw: usize, ph: usize, pw: usize,
) -> (Vec<f32>, usize, usize) {
    let hout = (h + 2 * ph - kh) / sh + 1;
    let wout = (wd + 2 * pw - kw) / sw + 1;
    let mut out = vec![0f32; cout * hout * wout];
    for co in 0..cout {
        for oh in 0..hout {
            for ow in 0..wout {
                let mut acc = 0f32;
                for ci in 0..cin {
                    let wbase = ((co * cin) + ci) * kh * kw;
                    let xbase = ci * h * wd;
                    for i in 0..kh {
                        let ih = oh * sh + i;
                        if ih < ph || ih - ph >= h { continue; }
                        for j in 0..kw {
                            let iw = ow * sw + j;
                            if iw < pw || iw - pw >= wd { continue; }
                            acc += wgt[wbase + i * kw + j] * x[xbase + (ih - ph) * wd + (iw - pw)];
                        }
                    }
                }
                out[(co * hout + oh) * wout + ow] = acc;
            }
        }
    }
    (out, hout, wout)
}

fn conv1d(
    x: &[f32], cin: usize, l: usize,
    wgt: &[f32], cout: usize, k: usize,
    stride: usize, pad: usize, dil: usize, bias: Option<&[f32]>,
) -> (Vec<f32>, usize) {
    let lout = (l + 2 * pad - dil * (k - 1) - 1) / stride + 1;
    let mut out = vec![0f32; cout * lout];
    for co in 0..cout {
        let b = bias.map(|b| b[co]).unwrap_or(0.0);
        for t in 0..lout {
            let mut acc = b;
            for ci in 0..cin {
                let wb = (co * cin + ci) * k;
                let xb = ci * l;
                for j in 0..k {
                    let idx = t as isize * stride as isize - pad as isize + (j * dil) as isize;
                    if idx >= 0 && (idx as usize) < l {
                        acc += wgt[wb + j] * x[xb + idx as usize];
                    }
                }
            }
            out[co * lout + t] = acc;
        }
    }
    (out, lout)
}

fn bn(t: &Tensors, x: &mut [f32], c: usize, l: usize, key: &str, affine: bool) {
    let k = format!("speaker_encoder.{key}");
    let rm = t.get(&format!("{k}.running_mean"));
    let rv = t.get(&format!("{k}.running_var"));
    let w = if affine { Some(t.get(&format!("{k}.weight"))) } else { None };
    let b = if affine { Some(t.get(&format!("{k}.bias"))) } else { None };
    for ch in 0..c {
        let inv = 1.0 / (rv[ch] + BN_EPS).sqrt();
        let (gg, bb) = match (w, b) { (Some(w), Some(b)) => (w[ch], b[ch]), _ => (1.0, 0.0) };
        for i in 0..l {
            let v = x[ch * l + i];
            x[ch * l + i] = (v - rm[ch]) * inv * gg + bb;
        }
    }
}

fn relu(x: &mut [f32]) {
    for v in x.iter_mut() { if *v < 0.0 { *v = 0.0; } }
}

fn sigmoid(v: f32) -> f32 { 1.0 / (1.0 + (-v).exp()) }

pub struct CampPlus<'a> { t: &'a Tensors }

impl<'a> CampPlus<'a> {
    pub fn new(t: &'a Tensors) -> Self { CampPlus { t } }
    fn w(&self, k: &str) -> &[f32] { self.t.get(&format!("speaker_encoder.{k}")) }

    fn res_block(&self, x: &[f32], cin: usize, cout: usize, h: usize, wd: usize, stride: usize, key: &str) -> (Vec<f32>, usize, usize) {
        let (mut o, h1, w1) = conv2d(x, cin, h, wd, self.w(&format!("{key}.conv1.weight")), cout, 3, 3, stride, 1, 1, 1);
        bn(self.t, &mut o, cout, h1 * w1, &format!("{key}.bn1"), true);
        relu(&mut o);
        let (mut o, h2, w2) = conv2d(&o, cout, h1, w1, self.w(&format!("{key}.conv2.weight")), cout, 3, 3, 1, 1, 1, 1);
        bn(self.t, &mut o, cout, h2 * w2, &format!("{key}.bn2"), true);
        let mut short: Vec<f32> = if stride != 1 || cin != cout {
            let (mut s, sh_, sw_) = conv2d(x, cin, h, wd, self.w(&format!("{key}.shortcut.0.weight")), cout, 1, 1, stride, 1, 0, 0);
            bn(self.t, &mut s, cout, sh_ * sw_, &format!("{key}.shortcut.1"), true);
            s
        } else {
            x.to_vec()
        };
        for i in 0..o.len() { short[i] += o[i]; }
        relu(&mut short);
        (short, h2, w2)
    }

    fn cam_layer(&self, x: &[f32], cin: usize, cout: usize, l: usize, dil: usize, key: &str) -> Vec<f32> {
        let (mut y, _) = conv1d(x, cin, l, self.w(&format!("{key}.linear_local.weight")), cout, 3, 1, dil, dil, None);
        let n_seg = (l + 99) / 100;
        let mut ctx = vec![0f32; cin * l];
        for c in 0..cin {
            let mut sum = 0f32;
            for i in 0..l { sum += x[c * l + i]; }
            let mean = sum / l as f32;
            for j in 0..n_seg {
                let a = j * 100;
                let b = ((j + 1) * 100).min(l);
                let mut s = 0f32;
                for i in a..b { s += x[c * l + i]; }
                let seg = s / (b - a) as f32;
                for i in a..b { ctx[c * l + i] = mean + seg; }
            }
        }
        let red = cin / 2;
        let (mut c1, _) = conv1d(&ctx, cin, l, self.w(&format!("{key}.linear1.weight")), red, 1, 1, 0, 1, Some(self.w(&format!("{key}.linear1.bias"))));
        relu(&mut c1);
        let (m2, _) = conv1d(&c1, red, l, self.w(&format!("{key}.linear2.weight")), cout, 1, 1, 0, 1, Some(self.w(&format!("{key}.linear2.bias"))));
        for c in 0..cout {
            for i in 0..l {
                y[c * l + i] *= sigmoid(m2[c * l + i]);
            }
        }
        y
    }

    fn dense_block(&self, x: &[f32], cin: usize, l: usize, num_layers: usize, growth: usize, bn_c: usize, dil: usize, prefix: &str) -> Vec<f32> {
        let mut cur = x.to_vec();
        for i in 0..num_layers {
            let in_c = cin + i * growth;
            let key = format!("xvector.{prefix}.tdnnd{}", i + 1);
            let mut a = cur.clone();
            bn(self.t, &mut a, in_c, l, &format!("{key}.nonlinear1.batchnorm"), true);
            relu(&mut a);
            let (mut b, _) = conv1d(&a, in_c, l, self.w(&format!("{key}.linear1.weight")), bn_c, 1, 1, 0, 1, None);
            bn(self.t, &mut b, bn_c, l, &format!("{key}.nonlinear2.batchnorm"), true);
            relu(&mut b);
            let y = self.cam_layer(&b, bn_c, growth, l, dil, &format!("{key}.cam_layer"));
            let mut next = Vec::with_capacity(cur.len() + y.len());
            next.extend_from_slice(&cur);
            next.extend_from_slice(&y);
            cur = next;
        }
        cur
    }

    fn transit(&self, x: &[f32], cin: usize, l: usize, key: &str) -> Vec<f32> {
        let mut a = x.to_vec();
        bn(self.t, &mut a, cin, l, &format!("xvector.{key}.nonlinear.batchnorm"), true);
        relu(&mut a);
        conv1d(&a, cin, l, self.w(&format!("xvector.{key}.linear.weight")), cin / 2, 1, 1, 0, 1, None).0
    }

    /// fbank (frames, 80) -> 192-d x-vector
    pub fn forward(&self, fbank: &[f32], frames: usize, mut dump: impl FnMut(&str, &[f32], Vec<usize>)) -> Vec<f32> {
        // (frames, 80) -> (80, frames)
        let mut x = vec![0f32; 80 * frames];
        for t in 0..frames {
            for c in 0..80 {
                x[c * frames + t] = fbank[t * 80 + c];
            }
        }
        // ---- FCM head ----
        let (mut h, mut hh, mut ww) = conv2d(&x, 1, 80, frames, self.w("head.conv1.weight"), 32, 3, 3, 1, 1, 1, 1);
        bn(self.t, &mut h, 32, hh * ww, "head.bn1", true);
        relu(&mut h);
        // FCM._make_layer strides = [stride, 1]: only the first block of each layer downsamples
        for i in 0..2 {
            let st = if i == 0 { 2 } else { 1 };
            let (o, a, b) = self.res_block(&h, 32, 32, hh, ww, st, &format!("head.layer1.{i}"));
            h = o; hh = a; ww = b;
        }
        for i in 0..2 {
            let st = if i == 0 { 2 } else { 1 };
            let (o, a, b) = self.res_block(&h, 32, 32, hh, ww, st, &format!("head.layer2.{i}"));
            h = o; hh = a; ww = b;
        }
        let (mut o, h2, w2) = conv2d(&h, 32, hh, ww, self.w("head.conv2.weight"), 32, 3, 3, 2, 1, 1, 1);
        bn(self.t, &mut o, 32, h2 * w2, "head.bn2", true);
        relu(&mut o);
        let head = o; // (32, h2, w2) reshaped to (32*h2, w2) is the same memory order
        let ch = 32 * h2;
        let l = w2;
        dump("c1_head", &head, vec![1, ch, l]);

        // ---- x-vector ----
        let (mut x, mut l) = conv1d(&head, ch, l, self.w("xvector.tdnn.linear.weight"), 128, 5, 2, 2, 1, None);
        bn(self.t, &mut x, 128, l, "xvector.tdnn.nonlinear.batchnorm", true);
        relu(&mut x);
        dump("c2_tdnn", &x, vec![1, 128, l]);

        let x1 = self.dense_block(&x, 128, l, 12, 32, 128, 1, "block1");
        dump("c2_block1", &x1, vec![1, 512, l]);
        let mut x = self.transit(&x1, 512, l, "transit1");
        dump("c2_transit1", &x, vec![1, 256, l]);

        let x2 = self.dense_block(&x, 256, l, 24, 32, 128, 2, "block2");
        dump("c2_block2", &x2, vec![1, 1024, l]);
        x = self.transit(&x2, 1024, l, "transit2");
        dump("c2_transit2", &x, vec![1, 512, l]);

        let x3 = self.dense_block(&x, 512, l, 16, 32, 128, 2, "block3");
        dump("c2_block3", &x3, vec![1, 1024, l]);
        x = self.transit(&x3, 1024, l, "transit3");
        dump("c2_transit3", &x, vec![1, 512, l]);

        bn(self.t, &mut x, 512, l, "xvector.out_nonlinear.batchnorm", true);
        relu(&mut x);
        dump("c2_out_nonlinear", &x, vec![1, 512, l]);

        // ---- stats pooling (mean + unbiased std over time) ----
        let mut stats = vec![0f32; 1024];
        for c in 0..512 {
            let mut s = 0f32;
            for i in 0..l { s += x[c * l + i]; }
            let mean = s / l as f32;
            let mut v = 0f32;
            for i in 0..l { let d = x[c * l + i] - mean; v += d * d; }
            let sd = (v / (l as f32 - 1.0)).sqrt();
            stats[c] = mean;
            stats[512 + c] = sd;
        }
        dump("c2_stats", &stats, vec![1, 1024]);

        let (mut d, _) = conv1d(&stats, 1024, 1, self.w("xvector.dense.linear.weight"), 192, 1, 1, 0, 1, None);
        bn(self.t, &mut d, 192, 1, "xvector.dense.nonlinear.batchnorm", false);
        dump("c2_dense", &d, vec![1, 192]);
        d
    }
}
