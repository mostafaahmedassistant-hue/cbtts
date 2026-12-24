//! ITU-R BS.1770-4 integrated loudness and the Turbo/Nano -27 LUFS reference normalisation,
//! matching pyloudnorm.Meter (K-weighting = RBJ high shelf 4 dB @1500 Hz Q .7071, high pass @38 Hz Q .5,
//! 400 ms gating blocks with 75 % overlap, -70 LUFS absolute and -10 LU relative gates).

fn shelf(g_db: f64, q: f64, fc: f64, rate: f64, high_shelf: bool) -> ([f64; 3], [f64; 3]) {
    let a = 10f64.powf(g_db / 40.0);
    let w0 = 2.0 * std::f64::consts::PI * (fc / rate);
    let alpha = w0.sin() / (2.0 * q);
    let (b0, b1, b2, a0, a1, a2) = if high_shelf {
        (
            a * ((a + 1.0) + (a - 1.0) * w0.cos() + 2.0 * a.sqrt() * alpha),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * w0.cos()),
            a * ((a + 1.0) + (a - 1.0) * w0.cos() - 2.0 * a.sqrt() * alpha),
            (a + 1.0) - (a - 1.0) * w0.cos() + 2.0 * a.sqrt() * alpha,
            2.0 * ((a - 1.0) - (a + 1.0) * w0.cos()),
            (a + 1.0) - (a - 1.0) * w0.cos() - 2.0 * a.sqrt() * alpha,
        )
    } else {
        (
            (1.0 + w0.cos()) / 2.0,
            -(1.0 + w0.cos()),
            (1.0 + w0.cos()) / 2.0,
            1.0 + alpha,
            -2.0 * w0.cos(),
            1.0 - alpha,
        )
    };
    ([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0])
}

fn lfilter(b: [f64; 3], a: [f64; 3], x: &[f32]) -> Vec<f64> {
    // scipy.signal.lfilter, direct form II transposed, zero initial state
    let mut y = vec![0f64; x.len()];
    let (mut z1, mut z2) = (0f64, 0f64);
    for i in 0..x.len() {
        let xi = x[i] as f64;
        let yi = b[0] * xi + z1;
        z1 = b[1] * xi - a[1] * yi + z2;
        z2 = b[2] * xi - a[2] * yi;
        y[i] = yi;
    }
    y
}

pub fn integrated_loudness(x: &[f32], rate: f64) -> f64 {
    let (bs, ba) = shelf(4.0, 0.7071067811865475, 1500.0, rate, true);
    let (ps, pa) = shelf(0.0, 0.5, 38.0, rate, false);
    let y1 = lfilter(bs, ba, x);
    let y1f: Vec<f32> = y1.iter().map(|v| *v as f32).collect();
    let y2 = lfilter(ps, pa, &y1f);
    let n = y2.len();
    let t = n as f64 / rate;
    let t_g = 0.400f64;
    let step = 0.25f64;
    let n_blocks = (((t - t_g) / (t_g * step)) + 1.0).round() as isize;
    if n_blocks <= 0 {
        return f64::NEG_INFINITY;
    }
    let mut z = vec![0f64; n_blocks as usize];
    for j in 0..n_blocks as usize {
        let l = (t_g * (j as f64 * step) * rate) as usize;
        let u = (t_g * (j as f64 * step + 1.0) * rate) as usize;
        let u = u.min(n);
        let mut s = 0f64;
        for i in l..u {
            s += y2[i] * y2[i];
        }
        z[j] = s / (t_g * rate);
    }
    let l: Vec<f64> = z.iter().map(|v| -0.691 + 10.0 * v.log10()).collect();
    let jg: Vec<usize> = (0..l.len()).filter(|&j| l[j] >= -70.0).collect();
    if jg.is_empty() {
        return f64::NEG_INFINITY;
    }
    let z_avg: f64 = jg.iter().map(|&j| z[j]).sum::<f64>() / jg.len() as f64;
    let gamma_r = -0.691 + 10.0 * z_avg.log10() - 10.0;
    let jg2: Vec<usize> = (0..l.len()).filter(|&j| l[j] > gamma_r && l[j] > -70.0).collect();
    let z_avg2: f64 = if jg2.is_empty() {
        0.0
    } else {
        jg2.iter().map(|&j| z[j]).sum::<f64>() / jg2.len() as f64
    };
    -0.691 + 10.0 * z_avg2.log10()
}

/// tts_turbo.norm_loudness: gain only, applied when the gain is finite and positive.
pub fn norm_loudness(x: &mut [f32], rate: f64, target_lufs: f64) -> (f64, f64) {
    let lufs = integrated_loudness(x, rate);
    let gain_db = target_lufs - lufs;
    let gain = 10f64.powf(gain_db / 20.0);
    if gain.is_finite() && gain > 0.0 {
        for v in x.iter_mut() {
            *v = (*v as f64 * gain) as f32;
        }
    }
    (lufs, gain_db)
}
