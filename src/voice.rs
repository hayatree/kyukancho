//! The voice prompt from a reference recording, in fp32: the reference audio at 24 kHz -> (1) 128-bin log-mel
//! spectrogram -> ECAPA-TDNN speaker encoder -> 2048-dim speaker embedding, and (2) the Mimi-type codec encoder
//! (SEANet convolutions -> 8-layer causal transformer -> downsampling -> split RVQ) -> 16 codes per 12.5 Hz frame.
//! The reference pipeline runs both in the model dtype (bf16); this one follows the float32 forward.
use crate::gpu::{A::*, Gpu, Ptr, R};
use crate::st;
use crate::talker::G;

pub const SR: usize = 24000;
const N_FFT: usize = 1024;
const HOP: usize = 256;
const N_MELS: usize = 128;
const BINS: usize = 2048;
pub const MAX_SECONDS: usize = 80; // the codec encoder's attention looks at 25 Hz positions, at most 2048

// ---------------------------------------------------------------- mel

/// librosa.filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000): Slaney mel scale and area norm.
fn mel_basis() -> Vec<f64> {
    let f_sp = 200.0 / 3.0;
    let (min_log_hz, min_log_mel, logstep) = (1000.0, 1000.0 / (200.0 / 3.0), (6.4f64).ln() / 27.0);
    let hz_to_mel = |f: f64| if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp };
    let mel_to_hz = |m: f64| if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m };
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(12000.0));
    let n = N_MELS + 2;
    let mel_f: Vec<f64> = (0..n).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n - 1) as f64)).collect();
    let nb = N_FFT / 2 + 1;
    let fft_f: Vec<f64> = (0..nb).map(|k| (SR as f64 / 2.0) * k as f64 / (nb - 1) as f64).collect();
    let mut w = vec![0f64; N_MELS * nb];
    for i in 0..N_MELS {
        let (d0, d1) = (mel_f[i + 1] - mel_f[i], mel_f[i + 2] - mel_f[i + 1]);
        let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
        for k in 0..nb {
            let lower = -(mel_f[i] - fft_f[k]) / d0;
            let upper = (mel_f[i + 2] - fft_f[k]) / d1;
            // weights are stored as float32 by librosa
            w[i * nb + k] = ((0f64.max(lower.min(upper)) * enorm) as f32) as f64;
        }
    }
    w
}

/// In-place radix-2 FFT of n = 2^k complex values.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for s in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (s + k, s + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

/// The reference's mel_spectrogram (reflect padding of (n_fft - hop) / 2, periodic Hann window, |STFT| with 1e-9
/// inside the square root, mel matrix, log(clamp(., 1e-5))) -> [frames][128].
pub fn mel(y: &[f32]) -> Vec<f32> {
    let pad = (N_FFT - HOP) / 2;
    let l = y.len() as isize;
    let at = |i: isize| -> f64 {
        let j = if i < 0 {
            -i
        } else if i >= l {
            2 * (l - 1) - i
        } else {
            i
        };
        y[j.clamp(0, l - 1) as usize] as f64
    };
    let lp = y.len() + 2 * pad;
    let frames = if lp >= N_FFT { (lp - N_FFT) / HOP + 1 } else { 0 };
    let win: Vec<f64> = (0..N_FFT).map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()) as f32 as f64).collect();
    let basis = mel_basis();
    let nb = N_FFT / 2 + 1;
    let mut out = vec![0f32; frames * N_MELS];
    let (mut re, mut im) = (vec![0f64; N_FFT], vec![0f64; N_FFT]);
    let mut mag = vec![0f64; nb];
    for f in 0..frames {
        for n in 0..N_FFT {
            re[n] = at((f * HOP + n) as isize - pad as isize) * win[n];
            im[n] = 0.0;
        }
        fft(&mut re, &mut im);
        for k in 0..nb {
            mag[k] = ((re[k] * re[k] + im[k] * im[k]) as f32 as f64 + 1e-9).sqrt() as f32 as f64;
        }
        for m in 0..N_MELS {
            let s: f64 = (0..nb).map(|k| basis[m * nb + k] * mag[k]).sum();
            out[f * N_MELS + m] = (s as f32).max(1e-5).ln();
        }
    }
    out
}

// ---------------------------------------------------------------- shared conv helpers

/// A Conv1d as a GEMM weight [cout][cin * k + 1] (bias, or zero, in the last column).
struct Conv {
    w: Ptr,
    cin: usize,
    cout: usize,
    k: usize,
    stride: usize,
    dil: usize,
}

#[allow(clippy::too_many_arguments)]
fn conv_w(g: &mut Gpu, f: &st::File, p: &str, cin: usize, cout: usize, k: usize, stride: usize, dil: usize, bias: bool) -> R<Conv> {
    let (w, sh) = f.floats(&format!("{p}.weight"))?;
    if w.len() != cout * cin * k {
        return Err(format!("{p}.weight: shape {sh:?}, expected [{cout}, {cin}, {k}]").into());
    }
    let b = if bias { f.floats(&format!("{p}.bias"))?.0 } else { vec![0.0; cout] };
    if b.len() != cout {
        return Err(format!("{p}.bias: {} values, expected {cout}", b.len()).into());
    }
    let mut o = Vec::with_capacity(cout * (cin * k + 1));
    for r in 0..cout {
        o.extend_from_slice(&w[r * cin * k..(r + 1) * cin * k]);
        o.push(b[r]);
    }
    Ok(Conv { w: g.upload_new(&o)?, cin, cout, k, stride, dil })
}

#[derive(Clone, Copy)]
enum Pad {
    Same,      // symmetric reflect padding of dil * (k - 1) / 2 (ECAPA)
    Causal,    // (k - 1) * dil + 1 - stride zeros on the left, zeros to complete the last frame (Mimi)
    CausalRep, // the same with the edge values replicated (Mimi's downsampling)
}

impl Conv {
    fn out_len(&self, l: usize) -> usize {
        match self.stride {
            1 => l,
            s => l.div_ceil(s),
        }
    }
    /// y (+)= conv(act(x)); `col` must hold (cin * k + 1) * out_len floats.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, g: &Gpu, x: Ptr, l: usize, pad: Pad, elu: bool, y: Ptr, beta: f32, col: Ptr, col_cap: usize) -> R<usize> {
        let lo = self.out_len(l);
        let rows = self.cin * self.k + 1;
        if rows * lo > col_cap {
            return Err(format!("voice: im2col needs {} floats, buffer holds {col_cap}", rows * lo).into());
        }
        let keff = (self.k - 1) * self.dil + 1;
        let (left, mode) = match pad {
            Pad::Same => (self.dil * (self.k - 1) / 2, 1),
            Pad::Causal => (keff - self.stride, 0),
            Pad::CausalRep => (keff - self.stride, 2),
        };
        g.k1(
            "im2col_g",
            rows * lo,
            &[
                P(x),
                P(col),
                I(self.cin as i32),
                I(l as i32),
                I(self.k as i32),
                I(self.stride as i32),
                I(self.dil as i32),
                I(left as i32),
                I(mode),
                I(elu as i32),
                I(0),
                I(lo as i32),
                I(1),
            ],
        )?;
        g.sgemm(lo, self.cout, rows, col, lo, self.w, rows, y, lo, beta)?;
        Ok(lo)
    }
}

// ---------------------------------------------------------------- ECAPA

struct SeRes2 {
    tdnn1: Conv,
    res2: Vec<Conv>, // 7 x (64 -> 64, k3, dilated)
    tdnn2: Conv,
    se1: Conv,
    se2: Conv,
}

pub struct Ecapa {
    b0: Conv,
    blocks: Vec<SeRes2>,
    mfa: Conv,
    asp_tdnn: Conv,
    asp_conv: Conv,
    fc: Conv,
}

impl Ecapa {
    pub fn new(g: &mut Gpu, f: &st::File) -> R<Self> {
        let p = "speaker_encoder";
        let b0 = conv_w(g, f, &format!("{p}.blocks.0.conv"), N_MELS, 512, 5, 1, 1, true)?;
        let mut blocks = vec![];
        for (i, dil) in [(1, 2), (2, 3), (3, 4)] {
            let q = format!("{p}.blocks.{i}");
            let mut res2 = vec![];
            for j in 0..7 {
                res2.push(conv_w(g, f, &format!("{q}.res2net_block.blocks.{j}.conv"), 64, 64, 3, 1, dil, true)?);
            }
            blocks.push(SeRes2 {
                tdnn1: conv_w(g, f, &format!("{q}.tdnn1.conv"), 512, 512, 1, 1, 1, true)?,
                res2,
                tdnn2: conv_w(g, f, &format!("{q}.tdnn2.conv"), 512, 512, 1, 1, 1, true)?,
                se1: conv_w(g, f, &format!("{q}.se_block.conv1"), 512, 128, 1, 1, 1, true)?,
                se2: conv_w(g, f, &format!("{q}.se_block.conv2"), 128, 512, 1, 1, 1, true)?,
            });
        }
        Ok(Ecapa {
            b0,
            blocks,
            mfa: conv_w(g, f, &format!("{p}.mfa.conv"), 1536, 1536, 1, 1, 1, true)?,
            asp_tdnn: conv_w(g, f, &format!("{p}.asp.tdnn.conv"), 4608, 128, 1, 1, 1, true)?,
            asp_conv: conv_w(g, f, &format!("{p}.asp.conv"), 128, 1536, 1, 1, 1, true)?,
            fc: conv_w(g, f, &format!("{p}.fc"), 3072, 2048, 1, 1, 1, true)?,
        })
    }

    /// Log-mel [T][128] -> speaker embedding [2048].
    pub fn embed(&self, g: &mut Gpu, mel: &[f32]) -> R<Vec<f32>> {
        let t = mel.len() / N_MELS;
        if t == 0 {
            return Err("speaker encoder: empty mel spectrogram".into());
        }
        let mut xt = vec![0f32; N_MELS * t];
        for (i, row) in mel.chunks(N_MELS).enumerate() {
            for (c, &v) in row.iter().enumerate() {
                xt[c * t + i] = v;
            }
        }
        let col_cap = 4609 * t;
        let bufs: Vec<Ptr> = (0..6).map(|_| g.alloc(4 * 4608 * t)).collect::<R<_>>()?;
        let col = g.alloc(4 * col_cap)?;
        let small = g.alloc(4 * 16384)?;
        let x = g.upload_new(&xt)?;
        let r = self.run(g, x, t, &bufs, col, col_cap, small);
        let out = r.and_then(|p| g.download::<f32>(p, 2048));
        for p in bufs {
            g.free(p, 4 * 4608 * t)?;
        }
        g.free(col, 4 * col_cap)?;
        g.free(small, 4 * 16384)?;
        g.free(x, 4 * xt.len())?;
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn run(&self, g: &Gpu, x: Ptr, t: usize, b: &[Ptr], col: Ptr, cap: usize, small: Ptr) -> R<Ptr> {
        let relu = |p: Ptr, n: usize| g.k1("relu", n, &[P(p), L(n as i64)]);
        let off = |p: Ptr, c: usize| p + (4 * c * t) as u64;
        let (h0, cat, tmp, hb, att) = (b[0], b[1], b[2], b[3], b[4]);
        self.b0.run(g, x, t, Pad::Same, false, h0, 0.0, col, cap)?;
        relu(h0, 512 * t)?;
        let mut input = h0;
        for (i, bl) in self.blocks.iter().enumerate() {
            let out = off(cat, 512 * i);
            // tdnn1
            bl.tdnn1.run(g, input, t, Pad::Same, false, hb, 0.0, col, cap)?;
            relu(hb, 512 * t)?;
            // Res2Net: chunk 0 as is, chunk 1 through its TDNN, chunk i >= 2 through its TDNN after adding the previous output
            g.copy(tmp, hb, 4 * 64 * t)?;
            for j in 1..8 {
                let src = off(hb, 64 * j);
                let prev = off(tmp, 64 * (j - 1));
                let dst = off(tmp, 64 * j);
                if j == 1 {
                    bl.res2[0].run(g, src, t, Pad::Same, false, dst, 0.0, col, cap)?;
                } else {
                    g.copy(att, src, 4 * 64 * t)?;
                    g.k1("add32", 64 * t, &[P(att), P(prev), L((64 * t) as i64)])?;
                    bl.res2[j - 1].run(g, att, t, Pad::Same, false, dst, 0.0, col, cap)?;
                }
                relu(dst, 64 * t)?;
            }
            // tdnn2, squeeze-excitation, residual
            bl.tdnn2.run(g, tmp, t, Pad::Same, false, out, 0.0, col, cap)?;
            relu(out, 512 * t)?;
            g.k("mean_t", (512, 1, 1), 256, 0, &[P(out), P(small), I(t as i32)])?;
            bl.se1.run(g, small, 1, Pad::Same, false, small + 4 * 1024, 0.0, col, cap)?;
            relu(small + 4 * 1024, 128)?;
            bl.se2.run(g, small + 4 * 1024, 1, Pad::Same, false, small + 4 * 2048, 0.0, col, cap)?;
            g.k1("se_scale", 512 * t, &[P(out), P(small + 4 * 2048), I(512), I(t as i32)])?;
            g.k1("add32", 512 * t, &[P(out), P(input), L((512 * t) as i64)])?;
            input = out;
        }
        // multi-layer feature aggregation
        self.mfa.run(g, cat, t, Pad::Same, false, hb, 0.0, col, cap)?;
        relu(hb, 1536 * t)?;
        // attentive statistics pooling
        let (mean, std) = (small, small + 4 * 1536);
        g.k("wstats", (1536, 1, 1), 256, 0, &[P(hb), P(0), P(mean), P(std), I(t as i32), F(1e-12)])?;
        g.copy(att, hb, 4 * 1536 * t)?;
        g.k1("rep_stats", 2 * 1536 * t, &[P(att), P(mean), P(std), I(1536), I(t as i32)])?;
        self.asp_tdnn.run(g, att, t, Pad::Same, false, tmp, 0.0, col, cap)?;
        relu(tmp, 128 * t)?;
        g.k1("tanh32", 128 * t, &[P(tmp), L((128 * t) as i64)])?;
        self.asp_conv.run(g, tmp, t, Pad::Same, false, h0, 0.0, col, cap)?;
        g.k("softmax_t", (1536, 1, 1), 256, 0, &[P(h0), I(t as i32)])?;
        let pooled = small + 4 * 4096; // [mean | std] (3072)
        g.k("wstats", (1536, 1, 1), 256, 0, &[P(hb), P(h0), P(pooled), P(pooled + 4 * 1536), I(t as i32), F(1e-12)])?;
        let emb = small + 4 * 8192; // after pooled (4096 .. 7168)
        self.fc.run(g, pooled, 1, Pad::Same, false, emb, 0.0, col, cap)?;
        Ok(emb)
    }
}

// ---------------------------------------------------------------- codec encoder

struct MimiLayer {
    ln1_w: Ptr,
    ln1_b: Ptr,
    qkv: Ptr, // [1536][512]
    o: Ptr,
    s_attn: Ptr,
    ln2_w: Ptr,
    ln2_b: Ptr,
    fc1: Ptr, // [2048][512]
    fc2: Ptr, // [512][2048]
    s_mlp: Ptr,
}

pub struct CodecEnc {
    conv0: Conv,
    stages: Vec<(Conv, Conv, Conv)>, // resblock conv1, resblock conv2, downsampling conv
    last: Conv,
    layers: Vec<MimiLayer>,
    down: Conv,
    sem_in: Ptr,
    ac_in: Ptr,
    sem_cb: Ptr, // [2048][256]
    ac_cb: Ptr,  // [15][2048][256]
    cos: Ptr,
    sin: Ptr,
}

impl CodecEnc {
    pub fn new(g: &mut Gpu, f: &st::File) -> R<Self> {
        let e = "encoder.encoder.layers";
        let conv0 = conv_w(g, f, &format!("{e}.0.conv"), 1, 64, 7, 1, 1, true)?;
        let mut stages = vec![];
        let mut c = 64;
        let mut idx = 1;
        for r in [4, 5, 6, 8] {
            let c1 = conv_w(g, f, &format!("{e}.{idx}.block.1.conv"), c, c / 2, 3, 1, 1, true)?;
            let c2 = conv_w(g, f, &format!("{e}.{idx}.block.3.conv"), c / 2, c, 1, 1, 1, true)?;
            let dn = conv_w(g, f, &format!("{e}.{}.conv", idx + 2), c, 2 * c, 2 * r, r, 1, true)?;
            stages.push((c1, c2, dn));
            c *= 2;
            idx += 3;
        }
        let last = conv_w(g, f, &format!("{e}.{}.conv", idx + 1), c, 512, 3, 1, 1, true)?;
        let t = "encoder.encoder_transformer.layers";
        let up = |g: &mut Gpu, n: &str, numel: usize| -> R<Ptr> {
            let (v, sh) = f.floats(n)?;
            if v.len() != numel {
                return Err(format!("{n}: shape {sh:?}, expected {numel} values").into());
            }
            g.upload_new(&v)
        };
        let mut layers = vec![];
        for i in 0..8 {
            let p = format!("{t}.{i}");
            let mut qkv = vec![];
            for w in ["q_proj", "k_proj", "v_proj"] {
                qkv.extend(f.floats(&format!("{p}.self_attn.{w}.weight"))?.0);
            }
            if qkv.len() != 3 * 512 * 512 {
                return Err(format!("{p}: q/k/v projections are not 512 x 512").into());
            }
            layers.push(MimiLayer {
                ln1_w: up(g, &format!("{p}.input_layernorm.weight"), 512)?,
                ln1_b: up(g, &format!("{p}.input_layernorm.bias"), 512)?,
                qkv: g.upload_new(&qkv)?,
                o: up(g, &format!("{p}.self_attn.o_proj.weight"), 512 * 512)?,
                s_attn: up(g, &format!("{p}.self_attn_layer_scale.scale"), 512)?,
                ln2_w: up(g, &format!("{p}.post_attention_layernorm.weight"), 512)?,
                ln2_b: up(g, &format!("{p}.post_attention_layernorm.bias"), 512)?,
                fc1: up(g, &format!("{p}.mlp.fc1.weight"), 2048 * 512)?,
                fc2: up(g, &format!("{p}.mlp.fc2.weight"), 512 * 2048)?,
                s_mlp: up(g, &format!("{p}.mlp_layer_scale.scale"), 512)?,
            });
        }
        let down = conv_w(g, f, "encoder.downsample.conv", 512, 512, 4, 2, 1, false)?;
        let q = "encoder.quantizer";
        let cb = |name: &str| -> R<Vec<f32>> {
            let (sum, _) = f.floats(&format!("{name}.embed_sum"))?;
            let (usage, _) = f.floats(&format!("{name}.cluster_usage"))?;
            if sum.len() != BINS * 256 || usage.len() != BINS {
                return Err(format!("{name}: codebook is not 2048 x 256").into());
            }
            Ok(sum.chunks(256).zip(&usage).flat_map(|(row, &u)| row.iter().map(move |v| v / u.max(1e-5))).collect())
        };
        let sem_cb = g.upload_new(&cb(&format!("{q}.semantic_residual_vector_quantizer.layers.0.codebook"))?)?;
        let mut ac = vec![];
        for i in 0..G - 1 {
            ac.extend(cb(&format!("{q}.acoustic_residual_vector_quantizer.layers.{i}.codebook"))?);
        }
        let ac_cb = g.upload_new(&ac)?;
        let sem_in = up(g, &format!("{q}.semantic_residual_vector_quantizer.input_proj.weight"), 256 * 512)?;
        let ac_in = up(g, &format!("{q}.acoustic_residual_vector_quantizer.input_proj.weight"), 256 * 512)?;
        let maxpos = MAX_SECONDS * 25 + 8;
        let (mut cs, mut sn) = (vec![0f32; maxpos * 32], vec![0f32; maxpos * 32]);
        for i in 0..32 {
            let inv = 1.0 / 10000f32.powf((2 * i) as f32 / 64.0);
            for p in 0..maxpos {
                cs[p * 32 + i] = (p as f32 * inv).cos();
                sn[p * 32 + i] = (p as f32 * inv).sin();
            }
        }
        Ok(CodecEnc { conv0, stages, last, layers, down, sem_in, ac_in, sem_cb, ac_cb, cos: g.upload_new(&cs)?, sin: g.upload_new(&sn)? })
    }

    /// 24 kHz audio -> [ceil(len / 1920)][16] codes.
    pub fn encode(&self, g: &mut Gpu, wav: &[f32]) -> R<Vec<[i32; G]>> {
        let l = wav.len();
        if l == 0 || l > MAX_SECONDS * SR {
            return Err(format!("reference audio: {:.1} s (up to {MAX_SECONDS} s)", l as f64 / SR as f64).into());
        }
        let big = 64 * l + 4096; // the widest activation: 64 channels at 24 kHz
        let col_cap = 200 * l + 65536;
        let a = g.alloc(4 * big)?;
        let b = g.alloc(4 * big)?;
        let h = g.alloc(4 * big)?;
        let col = g.alloc(4 * col_cap)?;
        let x = g.upload_new(wav)?;
        let n = l.div_ceil(1920);
        let codes = g.alloc(4 * (n + 8) * G)?;
        let r = self.run(g, x, l, a, b, h, col, col_cap, codes);
        let out = r.and_then(|t12| {
            let v = g.download::<i32>(codes, t12 * G)?;
            Ok(v.chunks(G).take(n.min(t12)).map(|c| c.try_into().unwrap()).collect())
        });
        for p in [a, b, h] {
            g.free(p, 4 * big)?;
        }
        g.free(col, 4 * col_cap)?;
        g.free(x, 4 * l)?;
        g.free(codes, 4 * (n + 8) * G)?;
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn run(&self, g: &Gpu, x: Ptr, l: usize, a: Ptr, b: Ptr, h: Ptr, col: Ptr, cap: usize, codes: Ptr) -> R<usize> {
        let mut t = self.conv0.run(g, x, l, Pad::Causal, false, a, 0.0, col, cap)?;
        let (mut cur, mut nxt) = (a, b);
        for (c1, c2, dn) in &self.stages {
            c1.run(g, cur, t, Pad::Causal, true, h, 0.0, col, cap)?;
            c2.run(g, h, t, Pad::Causal, true, cur, 1.0, col, cap)?; // + residual
            t = dn.run(g, cur, t, Pad::Causal, true, nxt, 0.0, col, cap)?;
            std::mem::swap(&mut cur, &mut nxt);
        }
        t = self.last.run(g, cur, t, Pad::Causal, true, nxt, 0.0, col, cap)?;
        std::mem::swap(&mut cur, &mut nxt);
        if t > MAX_SECONDS * 25 + 8 {
            return Err("reference audio too long for the codec encoder".into());
        }
        // transformer over [512][t], x in cur
        let (xn, qkv, att) = (nxt, h, col);
        let win = t as i32; // plain causal attention (the config's sliding window of 250 only applies to flash attention)
        for ly in &self.layers {
            g.k("norm_cols", (t as u32, 1, 1), 256, 0, &[P(cur), P(xn), P(ly.ln1_w), P(ly.ln1_b), I(512), I(t as i32), F(1e-5)])?;
            g.sgemm(t, 1536, 512, xn, t, ly.qkv, 512, qkv, t, 0.0)?;
            g.k("rope_cols", (t as u32, 16, 1), 32, 0, &[P(qkv), P(self.cos), P(self.sin), I(t as i32), I(64)])?;
            g.k("attn_win", (t as u32, 8, 1), 128, 0, &[P(qkv), P(att), I(t as i32), I(8), I(64), I(win), F(0.125)])?;
            g.sgemm(t, 512, 512, att, t, ly.o, 512, xn, t, 0.0)?;
            g.k1("add_scaled", 512 * t, &[P(cur), P(xn), P(ly.s_attn), I(512), I(t as i32)])?;
            g.k("norm_cols", (t as u32, 1, 1), 256, 0, &[P(cur), P(xn), P(ly.ln2_w), P(ly.ln2_b), I(512), I(t as i32), F(1e-5)])?;
            g.sgemm(t, 2048, 512, xn, t, ly.fc1, 512, qkv, t, 0.0)?;
            g.k1("gelu", 2048 * t, &[P(qkv), L((2048 * t) as i64)])?;
            g.sgemm(t, 512, 2048, qkv, t, ly.fc2, 2048, xn, t, 0.0)?;
            g.k1("add_scaled", 512 * t, &[P(cur), P(xn), P(ly.s_mlp), I(512), I(t as i32)])?;
        }
        let t12 = self.down.run(g, cur, t, Pad::CausalRep, false, nxt, 0.0, col, cap)?;
        // split RVQ: semantic codebook on its own projection, the acoustic ones on theirs, residual by residual
        let r = h;
        g.sgemm(t12, 256, 512, nxt, t12, self.sem_in, 512, r, t12, 0.0)?;
        g.k("vq_nearest", (t12 as u32, 1, 1), 256, 0, &[P(r), P(self.sem_cb), P(codes), I(G as i32), I(t12 as i32), I(256), I(BINS as i32)])?;
        g.sgemm(t12, 256, 512, nxt, t12, self.ac_in, 512, r, t12, 0.0)?;
        for q in 0..G - 1 {
            g.k(
                "vq_nearest",
                (t12 as u32, 1, 1),
                256,
                0,
                &[P(r), P(self.ac_cb + (4 * q * BINS * 256) as u64), P(codes + (4 * (q + 1)) as u64), I(G as i32), I(t12 as i32), I(256), I(BINS as i32)],
            )?;
        }
        Ok(t12)
    }
}
