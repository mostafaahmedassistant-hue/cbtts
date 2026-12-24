//! Chatterbox VoiceEncoder (Real-Time-Voice-Cloning GE2E style) and its partial-utterance front end.
use crate::st::Tensors;

pub const N_MELS: usize = 40;
pub const EMB: usize = 256;
pub const PARTIAL_FRAMES: usize = 160;
pub const RATE: f64 = 1.3;
pub const MIN_COVERAGE: f64 = 0.8;

pub struct Lstm { w_ih: Vec<f32>, w_hh: Vec<f32>, b_ih: Vec<f32>, b_hh: Vec<f32>, in_dim: usize, hid: usize }

impl Lstm {
    /// x: (t, in_dim); returns (t, hid) with torch gate order i, f, g, o
    pub fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let h4 = 4 * self.hid;
        let mut h = vec![0f32; self.hid];
        let mut c = vec![0f32; self.hid];
        let mut out = vec![0f32; t * self.hid];
        let mut gx = vec![0f32; t * h4];
        for ti in 0..t {
            let xr = &x[ti * self.in_dim..(ti + 1) * self.in_dim];
            for g in 0..h4 {
                let row = &self.w_ih[g * self.in_dim..(g + 1) * self.in_dim];
                let mut acc = self.b_ih[g] + self.b_hh[g];
                for i in 0..self.in_dim { acc += row[i] * xr[i]; }
                gx[ti * h4 + g] = acc;
            }
        }
        for ti in 0..t {
            for g in 0..h4 {
                let row = &self.w_hh[g * self.hid..(g + 1) * self.hid];
                let mut acc = gx[ti * h4 + g];
                for i in 0..self.hid { acc += row[i] * h[i]; }
                gx[ti * h4 + g] = acc;
            }
            for j in 0..self.hid {
                let ig = 1.0 / (1.0 + (-gx[ti * h4 + j]).exp());
                let fg = 1.0 / (1.0 + (-gx[ti * h4 + self.hid + j]).exp());
                let gg = (gx[ti * h4 + 2 * self.hid + j]).tanh();
                let og = 1.0 / (1.0 + (-gx[ti * h4 + 3 * self.hid + j]).exp());
                c[j] = fg * c[j] + ig * gg;
                h[j] = og * c[j].tanh();
                out[ti * self.hid + j] = h[j];
            }
        }
        out
    }
}

pub struct VoiceEncoder { layers: Vec<Lstm>, proj_w: Vec<f32>, proj_b: Vec<f32> }

impl VoiceEncoder {
    pub fn load(t: &Tensors) -> Self {
        let mut layers = vec![];
        for l in 0..3 {
            layers.push(Lstm {
                w_ih: t.get(&format!("lstm.weight_ih_l{l}")).clone(),
                w_hh: t.get(&format!("lstm.weight_hh_l{l}")).clone(),
                b_ih: t.get(&format!("lstm.bias_ih_l{l}")).clone(),
                b_hh: t.get(&format!("lstm.bias_hh_l{l}")).clone(),
                in_dim: if l == 0 { N_MELS } else { EMB },
                hid: EMB,
            });
        }
        VoiceEncoder { layers, proj_w: t.get("proj.weight").clone(), proj_b: t.get("proj.bias").clone() }
    }

    /// one partial: (PARTIAL_FRAMES, N_MELS) -> L2-normalised 256-d embedding
    pub fn embed_partial(&self, mel: &[f32]) -> Vec<f32> {
        let mut x = mel.to_vec();
        for l in &self.layers { x = l.forward(&x, PARTIAL_FRAMES); }
        let last = &x[(PARTIAL_FRAMES - 1) * EMB..PARTIAL_FRAMES * EMB];
        let mut e = vec![0f32; EMB];
        for o in 0..EMB {
            let row = &self.proj_w[o * EMB..(o + 1) * EMB];
            let mut acc = self.proj_b[o];
            for k in 0..EMB { acc += row[k] * last[k]; }
            e[o] = acc.max(0.0);
        }
        l2norm(&mut e);
        e
    }
}

pub fn l2norm(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 { for x in v.iter_mut() { *x /= n; } }
}

/// get_frame_step(overlap=0.5, rate=1.3) then get_num_wins(...)
pub fn partial_plan(n_frames: usize) -> (usize, usize, usize) {
    let frame_step = ((16000.0f64 / RATE) / PARTIAL_FRAMES as f64).round() as usize;
    let win = PARTIAL_FRAMES;
    let mut n_wins = if n_frames + frame_step >= win { (n_frames - win + frame_step) / frame_step } else { 0 };
    let remainder = if n_frames + frame_step >= win { (n_frames - win + frame_step) % frame_step } else { 0 };
    if n_wins == 0 || (remainder + (win - frame_step)) as f64 / win as f64 >= MIN_COVERAGE { n_wins += 1; }
    let target_len = win + frame_step * (n_wins - 1);
    (frame_step, n_wins, target_len)
}

/// mel (T, 40) -> (n_wins, PARTIAL_FRAMES, 40), zero padded on the right
pub fn partials(mel: &[f32], n_frames: usize) -> (Vec<f32>, usize, usize, usize) {
    let (frame_step, n_wins, target_len) = partial_plan(n_frames);
    let mut padded = mel.to_vec();
    if target_len > n_frames {
        padded.extend(std::iter::repeat(0f32).take((target_len - n_frames) * N_MELS));
    } else {
        padded.truncate(target_len * N_MELS);
    }
    let mut out = vec![0f32; n_wins * PARTIAL_FRAMES * N_MELS];
    for p in 0..n_wins {
        let st = p * frame_step;
        out[p * PARTIAL_FRAMES * N_MELS..(p + 1) * PARTIAL_FRAMES * N_MELS]
            .copy_from_slice(&padded[st * N_MELS..(st + PARTIAL_FRAMES) * N_MELS]);
    }
    (out, n_wins, frame_step, target_len)
}
