//! The 12 Hz speech codec's decoder (codes -> 24 kHz audio) on the GPU in fp32: RVQ decode -> causal conv ->
//! 8-layer sliding-window transformer -> 2 x (transposed conv + ConvNeXt) -> conv -> 4 x (SnakeBeta + transposed conv +
//! 3 residual units) -> SnakeBeta + conv. Decoded in chunks of 300 frames with 25 frames of left context, like the
//! reference's chunked_decode. Activations are [channels][time]; every convolution is a cuBLAS GEMM (bias as a row of
//! ones, im2col in time tiles, one GEMM per transposed convolution).
use crate::gpu::{A::*, Gpu, Ptr, R};
use crate::st;
use crate::talker::G;

const BINS: usize = 2048;
const CB: usize = 256; // codebook dim
const QD: usize = 512; // quantizer output
const LAT: usize = 1024;
const TH: usize = 512; // transformer width
const NH: usize = 16;
const HDIM: usize = 64;
const TFFN: usize = 1024;
const WIN: usize = 72;
pub const HOP: usize = 1920; // output samples per frame
const CHUNK: usize = 300;
const CONTEXT: usize = 25;
const MAXPOS: usize = CHUNK + CONTEXT;
const TILE_ELEMS: usize = 1 << 24; // im2col tile size (floats)

struct Conv {
    w: Ptr, // [cout][cin * k + 1], bias in the last column
    cin: usize,
    cout: usize,
    k: usize,
    dil: usize,
}

struct TConv {
    w: Ptr, // [(s * cout)][(2 * cin)]
    b: Ptr,
    cin: usize,
    cout: usize,
    s: usize,
}

struct Snake {
    ea: Ptr,
    ib: Ptr,
}

struct Ru {
    a1: Snake,
    c1: Conv,
    a2: Snake,
    c2: Conv,
}

struct Block {
    snake: Snake,
    up: TConv,
    ru: Vec<Ru>,
}

struct TfLayer {
    ln1: Ptr,
    qkv: Ptr, // [3 * 1024][512]
    o: Ptr,   // [512][1024]
    s_attn: Ptr,
    ln2: Ptr,
    gu: Ptr,   // [2 * 1024][512]
    down: Ptr, // [512][1024]
    s_mlp: Ptr,
}

struct ConvNext {
    dw_w: Ptr,
    dw_b: Ptr,
    ln_w: Ptr,
    ln_b: Ptr,
    pw1: Ptr,
    pw1_b: Ptr,
    pw2: Ptr,
    pw2_b: Ptr,
    gamma: Ptr,
}

pub struct Codec {
    emb: Ptr, // [16][BINS][CB]
    first_out: Ptr,
    rest_out: Ptr,
    pre_conv: Conv,
    in_proj: Ptr,
    in_b: Ptr,
    layers: Vec<TfLayer>,
    norm: Ptr,
    out_proj: Ptr,
    out_b: Ptr,
    cos: Ptr,
    sin: Ptr,
    eps: f32,
    up: Vec<(TConv, ConvNext)>,
    dec0: Conv,
    blocks: Vec<Block>,
    fin_snake: Snake,
    fin: Conv,
}

struct Ld<'a> {
    f: &'a st::File,
}

impl Ld<'_> {
    fn get(&self, name: &str, numel: usize) -> R<Vec<f32>> {
        let (v, shape) = self.f.f32s(name)?;
        if v.len() != numel {
            return Err(format!("speech tokenizer: {name} has shape {shape:?}, expected {numel} values").into());
        }
        Ok(v)
    }
    fn up(&self, g: &mut Gpu, name: &str, numel: usize) -> R<Ptr> {
        g.upload_new(&self.get(name, numel)?)
    }
    /// Conv1d [cout][cin][k] + bias -> [cout][cin * k + 1].
    fn conv(&self, g: &mut Gpu, p: &str, cin: usize, cout: usize, k: usize, dil: usize) -> R<Conv> {
        let w = self.get(&format!("{p}.weight"), cout * cin * k)?;
        let b = self.get(&format!("{p}.bias"), cout)?;
        let mut o = Vec::with_capacity(cout * (cin * k + 1));
        for r in 0..cout {
            o.extend_from_slice(&w[r * cin * k..(r + 1) * cin * k]);
            o.push(b[r]);
        }
        Ok(Conv { w: g.upload_new(&o)?, cin, cout, k, dil })
    }
    /// ConvTranspose1d [cin][cout][2s] -> [(r, o)][(h, c)] = w[c][o][r + h s].
    fn tconv(&self, g: &mut Gpu, p: &str, cin: usize, cout: usize, s: usize) -> R<TConv> {
        let w = self.get(&format!("{p}.weight"), cin * cout * 2 * s)?;
        let mut tw = vec![0f32; s * cout * 2 * cin];
        for r in 0..s {
            for o in 0..cout {
                for h in 0..2 {
                    for c in 0..cin {
                        tw[(r * cout + o) * 2 * cin + h * cin + c] = w[(c * cout + o) * 2 * s + r + h * s];
                    }
                }
            }
        }
        Ok(TConv { w: g.upload_new(&tw)?, b: self.up(g, &format!("{p}.bias"), cout)?, cin, cout, s })
    }
    fn snake(&self, g: &mut Gpu, p: &str, c: usize) -> R<Snake> {
        let a = self.get(&format!("{p}.alpha"), c)?;
        let b = self.get(&format!("{p}.beta"), c)?;
        let ea: Vec<f32> = a.iter().map(|v| v.exp()).collect();
        let ib: Vec<f32> = b.iter().map(|v| 1.0 / (v.exp() + 1e-9)).collect();
        Ok(Snake { ea: g.upload_new(&ea)?, ib: g.upload_new(&ib)? })
    }
}

impl Codec {
    pub fn new(g: &mut Gpu, dir: &str) -> R<Self> {
        let f = st::File::open(&format!("{dir}/model.safetensors"))?;
        let l = Ld { f: &f };
        let d = "decoder";
        // codebooks: embedding_sum / clamp(cluster_usage, 1e-5), semantic first then the 15 acoustic ones
        let mut emb = Vec::with_capacity(G * BINS * CB);
        for q in 0..G {
            let p =
                if q == 0 { format!("{d}.quantizer.rvq_first.vq.layers.0._codebook") } else { format!("{d}.quantizer.rvq_rest.vq.layers.{}._codebook", q - 1) };
            let sum = l.get(&format!("{p}.embedding_sum"), BINS * CB)?;
            let usage = l.get(&format!("{p}.cluster_usage"), BINS)?;
            for (i, row) in sum.chunks(CB).enumerate() {
                let u = usage[i].max(1e-5);
                emb.extend(row.iter().map(|v| v / u));
            }
        }
        let emb = g.upload_new(&emb)?;
        let first_out = l.up(g, &format!("{d}.quantizer.rvq_first.output_proj.weight"), QD * CB)?;
        let rest_out = l.up(g, &format!("{d}.quantizer.rvq_rest.output_proj.weight"), QD * CB)?;
        let pre_conv = l.conv(g, &format!("{d}.pre_conv.conv"), QD, LAT, 3, 1)?;
        let t = format!("{d}.pre_transformer");
        let mut layers = vec![];
        for i in 0..8 {
            let p = format!("{t}.layers.{i}");
            let mut qkv = l.get(&format!("{p}.self_attn.q_proj.weight"), NH * HDIM * TH)?;
            qkv.extend(l.get(&format!("{p}.self_attn.k_proj.weight"), NH * HDIM * TH)?);
            qkv.extend(l.get(&format!("{p}.self_attn.v_proj.weight"), NH * HDIM * TH)?);
            let mut gu = l.get(&format!("{p}.mlp.gate_proj.weight"), TFFN * TH)?;
            gu.extend(l.get(&format!("{p}.mlp.up_proj.weight"), TFFN * TH)?);
            layers.push(TfLayer {
                ln1: l.up(g, &format!("{p}.input_layernorm.weight"), TH)?,
                qkv: g.upload_new(&qkv)?,
                o: l.up(g, &format!("{p}.self_attn.o_proj.weight"), TH * NH * HDIM)?,
                s_attn: l.up(g, &format!("{p}.self_attn_layer_scale.scale"), TH)?,
                ln2: l.up(g, &format!("{p}.post_attention_layernorm.weight"), TH)?,
                gu: g.upload_new(&gu)?,
                down: l.up(g, &format!("{p}.mlp.down_proj.weight"), TH * TFFN)?,
                s_mlp: l.up(g, &format!("{p}.mlp_layer_scale.scale"), TH)?,
            });
        }
        let half = HDIM / 2;
        let (mut cs, mut sn) = (vec![0f32; MAXPOS * half], vec![0f32; MAXPOS * half]);
        for i in 0..half {
            let inv = 1.0 / 10000f32.powf((2 * i) as f32 / HDIM as f32);
            for p in 0..MAXPOS {
                let a = p as f32 * inv;
                cs[p * half + i] = a.cos();
                sn[p * half + i] = a.sin();
            }
        }
        let mut up = vec![];
        for i in 0..2 {
            let p = format!("{d}.upsample.{i}");
            let w = l.get(&format!("{p}.0.conv.weight"), LAT * LAT * 2)?;
            // kernel == stride: y[o][2i + r] = sum_c w[c][o][r] x[c][i] -> GEMM weight [(r, o)][c]
            let mut tw = vec![0f32; 2 * LAT * LAT];
            for r in 0..2 {
                for o in 0..LAT {
                    for c in 0..LAT {
                        tw[(r * LAT + o) * LAT + c] = w[(c * LAT + o) * 2 + r];
                    }
                }
            }
            let up_t = TConv { w: g.upload_new(&tw)?, b: l.up(g, &format!("{p}.0.conv.bias"), LAT)?, cin: LAT, cout: LAT, s: 2 };
            let cn = ConvNext {
                dw_w: l.up(g, &format!("{p}.1.dwconv.conv.weight"), LAT * 7)?,
                dw_b: l.up(g, &format!("{p}.1.dwconv.conv.bias"), LAT)?,
                ln_w: l.up(g, &format!("{p}.1.norm.weight"), LAT)?,
                ln_b: l.up(g, &format!("{p}.1.norm.bias"), LAT)?,
                pw1: l.up(g, &format!("{p}.1.pwconv1.weight"), 4 * LAT * LAT)?,
                pw1_b: l.up(g, &format!("{p}.1.pwconv1.bias"), 4 * LAT)?,
                pw2: l.up(g, &format!("{p}.1.pwconv2.weight"), LAT * 4 * LAT)?,
                pw2_b: l.up(g, &format!("{p}.1.pwconv2.bias"), LAT)?,
                gamma: l.up(g, &format!("{p}.1.gamma"), LAT)?,
            };
            up.push((up_t, cn));
        }
        let dec0 = l.conv(g, &format!("{d}.decoder.0.conv"), LAT, 1536, 7, 1)?;
        let mut blocks = vec![];
        let rates = [8, 5, 4, 3];
        let mut c = 1536;
        for (i, &s) in rates.iter().enumerate() {
            let p = format!("{d}.decoder.{}.block", i + 1);
            let co = c / 2;
            let mut ru = vec![];
            for (j, dil) in [1, 3, 9].into_iter().enumerate() {
                let q = format!("{p}.{}", j + 2);
                ru.push(Ru {
                    a1: l.snake(g, &format!("{q}.act1"), co)?,
                    c1: l.conv(g, &format!("{q}.conv1.conv"), co, co, 7, dil)?,
                    a2: l.snake(g, &format!("{q}.act2"), co)?,
                    c2: l.conv(g, &format!("{q}.conv2.conv"), co, co, 1, 1)?,
                });
            }
            blocks.push(Block { snake: l.snake(g, &format!("{p}.0"), c)?, up: l.tconv(g, &format!("{p}.1.conv"), c, co, s)?, ru });
            c = co;
        }
        let fin_snake = l.snake(g, &format!("{d}.decoder.5"), c)?;
        let fin = l.conv(g, &format!("{d}.decoder.6.conv"), c, 1, 7, 1)?;
        Ok(Codec {
            emb,
            first_out,
            rest_out,
            pre_conv,
            in_proj: l.up(g, &format!("{t}.input_proj.weight"), TH * LAT)?,
            in_b: l.up(g, &format!("{t}.input_proj.bias"), TH)?,
            layers,
            norm: l.up(g, &format!("{t}.norm.weight"), TH)?,
            out_proj: l.up(g, &format!("{t}.output_proj.weight"), LAT * TH)?,
            out_b: l.up(g, &format!("{t}.output_proj.bias"), LAT)?,
            cos: g.upload_new(&cs)?,
            sin: g.upload_new(&sn)?,
            eps: 1e-5,
            up,
            dec0,
            blocks,
            fin_snake,
            fin,
        })
    }

    /// y[n][T] (+)= W[n][k] x[k][T]
    #[allow(clippy::too_many_arguments)]
    fn lin(g: &Gpu, x: Ptr, t: usize, k: usize, w: Ptr, n: usize, y: Ptr, beta: f32) -> R<()> {
        g.sgemm(t, n, k, x, t, w, k, y, t, beta)
    }

    /// Stride-1 causal convolution (left padding (k - 1) * dil), optional SnakeBeta on the input; beta 1 adds onto y.
    #[allow(clippy::too_many_arguments)]
    fn conv(g: &Gpu, c: &Conv, x: Ptr, l: usize, snake: Option<&Snake>, y: Ptr, beta: f32, col: Ptr) -> R<()> {
        let rows = c.cin * c.k + 1;
        let tile = (TILE_ELEMS / rows).max(1);
        let pad = (c.k - 1) * c.dil;
        let (ea, ib) = snake.map(|s| (s.ea, s.ib)).unwrap_or((0, 0));
        let mut t0 = 0;
        while t0 < l {
            let lt = tile.min(l - t0);
            g.k1(
                "im2col",
                rows * lt,
                &[P(x), P(col), P(ea), P(ib), I(c.cin as i32), I(l as i32), I(c.k as i32), I(c.dil as i32), I(pad as i32), I(t0 as i32), I(lt as i32), I(1)],
            )?;
            g.sgemm(lt, c.cout, rows, col, lt, c.w, rows, y + 4 * t0 as u64, l, beta)?;
            t0 += lt;
        }
        Ok(())
    }

    /// Transposed convolution with kernel 2s (or s when `exact`), stride s, causal right trim: [cin][T] -> [cout][T s].
    #[allow(clippy::too_many_arguments)]
    fn tconv(g: &Gpu, tc: &TConv, x: Ptr, t: usize, snake: Option<&Snake>, y: Ptr, inb: Ptr, pb: Ptr, exact: bool) -> R<()> {
        let k = if exact { tc.cin } else { 2 * tc.cin };
        let src = if exact {
            x
        } else {
            let (ea, ib) = snake.map(|s| (s.ea, s.ib)).unwrap_or((0, 0));
            g.k1("tconv_in", tc.cin * t, &[P(x), P(inb), P(ea), P(ib), I(tc.cin as i32), I(t as i32)])?;
            inb
        };
        g.sgemm(t, tc.s * tc.cout, k, src, t, tc.w, k, pb, t, 0.0)?;
        g.k1("unshuffle", tc.cout * t * tc.s, &[P(pb), P(y), P(tc.b), I(tc.cout as i32), I(t as i32), I(tc.s as i32)])
    }

    /// One chunk of frames [t][16] -> t * HOP samples.
    pub fn forward(&self, g: &mut Gpu, codes: &[[i32; G]]) -> R<Vec<f32>> {
        let t = codes.len();
        if t == 0 || t > MAXPOS {
            return Err(format!("codec: {t} frames in one chunk (1..={MAXPOS})").into());
        }
        if codes.iter().flatten().any(|&c| c < 0 || c as usize >= BINS) {
            return Err("codec: code outside the codebook".into());
        }
        let n_out = t * HOP;
        // the largest buffer: the last transposed conv's input, 2 x 192 channels at 8 kHz
        let big = 2 * 192 * 640 * t;
        let a = g.alloc(4 * big)?;
        let b = g.alloc(4 * big)?;
        let h = g.alloc(4 * big)?;
        let col = g.alloc(4 * TILE_ELEMS)?;
        let pb = g.alloc(4 * big)?;
        let flat: Vec<i32> = codes.iter().flatten().copied().collect();
        let cd = g.upload_new(&flat)?;
        let r = self.run(g, t, cd, a, b, h, col, pb);
        let out = r.and_then(|w| g.download::<f32>(w, n_out));
        for p in [a, b, h, pb] {
            g.free(p, 4 * big)?;
        }
        g.free(col, 4 * TILE_ELEMS)?;
        g.free(cd, 4 * flat.len())?;
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn run(&self, g: &Gpu, t: usize, cd: Ptr, a: Ptr, b: Ptr, h: Ptr, col: Ptr, pb: Ptr) -> R<Ptr> {
        // RVQ: semantic codebook, then the acoustic ones, each through its output projection
        g.k("rvq_sum", (t as u32, 1, 1), 256, 0, &[P(h), P(self.emb), P(cd), I(0), I(1), I(t as i32), I(CB as i32), I(BINS as i32)])?;
        Self::lin(g, h, t, CB, self.first_out, QD, a, 0.0)?;
        g.k("rvq_sum", (t as u32, 1, 1), 256, 0, &[P(h), P(self.emb), P(cd), I(1), I(G as i32), I(t as i32), I(CB as i32), I(BINS as i32)])?;
        Self::lin(g, h, t, CB, self.rest_out, QD, b, 0.0)?;
        g.k1("add32", QD * t, &[P(a), P(b), L((QD * t) as i64)])?;
        Self::conv(g, &self.pre_conv, a, t, None, b, 0.0, col)?; // b: [1024][t]
        // transformer: x in a [512][t]
        Self::lin(g, b, t, LAT, self.in_proj, TH, a, 0.0)?;
        g.k1("bias_add", TH * t, &[P(a), P(self.in_b), I(TH as i32), I(t as i32)])?;
        let qkv = pb; // [3072][t]
        let xn = h;
        let att = col;
        for ly in &self.layers {
            g.k("norm_cols", (t as u32, 1, 1), 256, 0, &[P(a), P(xn), P(ly.ln1), P(0), I(TH as i32), I(t as i32), F(self.eps)])?;
            Self::lin(g, xn, t, TH, ly.qkv, 3 * NH * HDIM, qkv, 0.0)?;
            g.k("rope_cols", (t as u32, 2 * NH as u32, 1), (HDIM / 2) as u32, 0, &[P(qkv), P(self.cos), P(self.sin), I(t as i32), I(HDIM as i32)])?;
            g.k(
                "attn_win",
                (t as u32, NH as u32, 1),
                128,
                0,
                &[P(qkv), P(att), I(t as i32), I(NH as i32), I(HDIM as i32), I(WIN as i32), F(1.0 / (HDIM as f32).sqrt())],
            )?;
            Self::lin(g, att, t, NH * HDIM, ly.o, TH, xn, 0.0)?;
            g.k1("add_scaled", TH * t, &[P(a), P(xn), P(ly.s_attn), I(TH as i32), I(t as i32)])?;
            g.k("norm_cols", (t as u32, 1, 1), 256, 0, &[P(a), P(xn), P(ly.ln2), P(0), I(TH as i32), I(t as i32), F(self.eps)])?;
            Self::lin(g, xn, t, TH, ly.gu, 2 * TFFN, qkv, 0.0)?;
            g.k1("silu_mul_cols", TFFN * t, &[P(qkv), P(att), I(TFFN as i32), I(t as i32)])?;
            Self::lin(g, att, t, TFFN, ly.down, TH, xn, 0.0)?;
            g.k1("add_scaled", TH * t, &[P(a), P(xn), P(ly.s_mlp), I(TH as i32), I(t as i32)])?;
        }
        g.k("norm_cols", (t as u32, 1, 1), 256, 0, &[P(a), P(xn), P(self.norm), P(0), I(TH as i32), I(t as i32), F(self.eps)])?;
        Self::lin(g, xn, t, TH, self.out_proj, LAT, b, 0.0)?;
        g.k1("bias_add", LAT * t, &[P(b), P(self.out_b), I(LAT as i32), I(t as i32)])?;
        // upsampling x4 with ConvNeXt blocks: x in b
        let mut tt = t;
        let (mut x, mut y) = (b, a);
        for (tc, cn) in &self.up {
            Self::tconv(g, tc, x, tt, None, y, 0, pb, true)?;
            tt *= 2;
            std::mem::swap(&mut x, &mut y);
            g.k1("dwconv", LAT * tt, &[P(x), P(y), P(cn.dw_w), P(cn.dw_b), I(LAT as i32), I(tt as i32), I(7)])?;
            g.k("norm_cols", (tt as u32, 1, 1), 256, 0, &[P(y), P(h), P(cn.ln_w), P(cn.ln_b), I(LAT as i32), I(tt as i32), F(1e-6)])?;
            Self::lin(g, h, tt, LAT, cn.pw1, 4 * LAT, pb, 0.0)?;
            g.k1("bias_add", 4 * LAT * tt, &[P(pb), P(cn.pw1_b), I(4 * LAT as i32), I(tt as i32)])?;
            g.k1("gelu", 4 * LAT * tt, &[P(pb), L((4 * LAT * tt) as i64)])?;
            Self::lin(g, pb, tt, 4 * LAT, cn.pw2, LAT, y, 0.0)?;
            g.k1("bias_add", LAT * tt, &[P(y), P(cn.pw2_b), I(LAT as i32), I(tt as i32)])?;
            g.k1("add_scaled", LAT * tt, &[P(x), P(y), P(cn.gamma), I(LAT as i32), I(tt as i32)])?;
        }
        Self::conv(g, &self.dec0, x, tt, None, y, 0.0, col)?;
        std::mem::swap(&mut x, &mut y);
        for bl in &self.blocks {
            Self::tconv(g, &bl.up, x, tt, Some(&bl.snake), y, h, pb, false)?;
            tt *= bl.up.s;
            std::mem::swap(&mut x, &mut y);
            for ru in &bl.ru {
                Self::conv(g, &ru.c1, x, tt, Some(&ru.a1), h, 0.0, col)?;
                Self::conv(g, &ru.c2, h, tt, Some(&ru.a2), x, 1.0, col)?; // + residual
            }
        }
        Self::conv(g, &self.fin, x, tt, Some(&self.fin_snake), y, 0.0, col)?;
        g.k1("clamp1", tt, &[P(y), L(tt as i64)])?;
        Ok(y)
    }

    /// The reference's chunked_decode: chunks of 300 frames, each with up to 25 frames of left context.
    pub fn decode(&self, g: &mut Gpu, codes: &[[i32; G]]) -> R<Vec<f32>> {
        let mut out = Vec::with_capacity(codes.len() * HOP);
        let mut start = 0;
        while start < codes.len() {
            let end = (start + CHUNK).min(codes.len());
            let ctx = if start > CONTEXT { CONTEXT } else { start };
            let w = self.forward(g, &codes[start - ctx..end])?;
            out.extend_from_slice(&w[ctx * HOP..]);
            start = end;
        }
        Ok(out)
    }
}
