//! Qwen3-TTS talker and code predictor on the GPU: weights, prompt assembly, prefill and one frame step
//! (capturable as a CUDA graph).
//!
//! One frame (0.08 s), for B slots at once: code predictor over [talker hidden, first code] -> 15 more codes, one at
//! a time -> sum of the 16 code embeddings + the next text embedding -> talker step -> logits of the next frame's
//! first code. The prompt (text, reference transcript and reference codes) is built per slot, so slots may read
//! different texts; each slot keeps its own KV position.
use crate::gpu::{A::*, Arena, Gpu, Ptr, R, f2b, rb};
use crate::{json, st};
use cudarc::driver::sys;

pub const H: usize = 2048; // talker width (also the text and code embedding width)
const FFN: usize = 6144;
const PH: usize = 1024; // code predictor width
const PFFN: usize = 3072;
const NQ: usize = 16;
const NK: usize = 8;
const HD: usize = 128;
const QKV: usize = (NQ + 2 * NK) * HD;
const QW: usize = NQ * HD;
pub const V: usize = 3072; // talker codes (first codebook + control codes)
pub const PV: usize = 2048; // codes of codebooks 1..15
pub const G: usize = 16; // codebooks per frame
const TEXT_VOCAB: usize = 151936;
const ATT_CH: usize = 64;
const PMAX: usize = 64; // code predictor KV length (17 positions are used)
const MAX_SLOTS: usize = 1024;

// control ids (config.json, checked in check_config)
pub const CODEC_PAD: i32 = 2148;
pub const CODEC_BOS: i32 = 2149;
pub const CODEC_EOS: i32 = 2150;
const CODEC_THINK: i32 = 2154;
const CODEC_NOTHINK: i32 = 2155;
const CODEC_THINK_BOS: i32 = 2156;
const CODEC_THINK_EOS: i32 = 2157;
const TTS_PAD: i32 = 151671;
const TTS_BOS: i32 = 151672;
const TTS_EOS: i32 = 151673;

pub struct Lin {
    w: Ptr,
    b: Option<Ptr>,
    n: usize,
    k: usize,
}

impl Lin {
    fn fwd(&self, g: &Gpu, x: Ptr, ldx: usize, y: Ptr, ldy: usize, m: usize) -> R<()> {
        let beta = match self.b {
            Some(b) => {
                g.k1("fill_bias", m * self.n, &[P(y), P(b), I(m as i32), I(self.n as i32), I(ldy as i32)])?;
                1.0
            }
            None => 0.0,
        };
        g.gemm(x, ldx, self.w, y, ldy, m, self.n, self.k, beta)
    }
}

struct Layer {
    ln1: Ptr,
    qkv: Lin,
    qn: Ptr,
    kn: Ptr,
    o: Lin,
    ln2: Ptr,
    gu: Lin,
    down: Lin,
}

pub struct Tf {
    layers: Vec<Layer>,
    norm: Ptr,
    h: usize,
    ffn: usize,
    maxlen: usize,
    kc: Vec<Ptr>,
    vc: Vec<Ptr>,
}

impl Tf {
    /// Byte offset of slot s in a layer cache [slots, nk, maxlen, hd].
    fn slot_off(&self, s: usize) -> u64 {
        (2 * s * NK * self.maxlen * HD) as u64
    }
}

struct Scratch {
    xn: Ptr,
    qkv: Ptr,
    att: Ptr,
    tmp: Ptr,
    gu: Ptr,
    act: Ptr,
}

struct Loader<'a> {
    f: &'a st::File,
    a: Arena,
}

impl Loader<'_> {
    fn cat(&mut self, g: &mut Gpu, names: &[String], want: &[usize]) -> R<Ptr> {
        let mut parts = vec![];
        let mut rows = 0;
        for n in names {
            let t = self.f.get(n)?;
            if t.dtype != "BF16" {
                return Err(format!("{n}: expected BF16, got {}", t.dtype).into());
            }
            if t.shape.len() != want.len() || t.shape[1..] != want[1..] {
                return Err(format!("{n}: shape {:?} does not fit {want:?}", t.shape).into());
            }
            rows += t.shape[0];
            parts.push(t.data);
        }
        if rows != want[0] {
            return Err(format!("{}: {rows} rows, expected {}", names.join(" + "), want[0]).into());
        }
        self.a.put(g, &parts)
    }
    fn one(&mut self, g: &mut Gpu, n: &str, want: &[usize]) -> R<Ptr> {
        self.cat(g, &[n.to_string()], want)
    }
    fn lin(&mut self, g: &mut Gpu, names: &[String], n: usize, k: usize, bias: bool) -> R<Lin> {
        let w = self.cat(g, names, &[n, k])?;
        let b = if bias { Some(self.one(g, &names[0].replace(".weight", ".bias"), &[n])?) } else { None };
        Ok(Lin { w, b, n, k })
    }
    fn lin1(&mut self, g: &mut Gpu, name: &str, n: usize, k: usize, bias: bool) -> R<Lin> {
        self.lin(g, &[format!("{name}.weight")], n, k, bias)
    }
    #[allow(clippy::too_many_arguments)]
    fn tf(&mut self, g: &mut Gpu, p: &str, n: usize, h: usize, ffn: usize, slots: usize, maxlen: usize) -> R<Tf> {
        let mut layers = vec![];
        let (mut kc, mut vc) = (vec![], vec![]);
        for i in 0..n {
            let l = format!("{p}.layers.{i}");
            let a = format!("{l}.self_attn");
            layers.push(Layer {
                ln1: self.one(g, &format!("{l}.input_layernorm.weight"), &[h])?,
                qkv: self.lin(g, &[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")], QKV, h, false)?,
                qn: self.one(g, &format!("{a}.q_norm.weight"), &[HD])?,
                kn: self.one(g, &format!("{a}.k_norm.weight"), &[HD])?,
                o: self.lin1(g, &format!("{a}.o_proj"), h, QW, false)?,
                ln2: self.one(g, &format!("{l}.post_attention_layernorm.weight"), &[h])?,
                gu: self.lin(g, &[format!("{l}.mlp.gate_proj.weight"), format!("{l}.mlp.up_proj.weight")], 2 * ffn, h, false)?,
                down: self.lin1(g, &format!("{l}.mlp.down_proj"), h, ffn, false)?,
            });
            kc.push(g.alloc_bf16(slots * NK * maxlen * HD)?);
            vc.push(g.alloc_bf16(slots * NK * maxlen * HD)?);
        }
        let norm = self.one(g, &format!("{p}.norm.weight"), &[h])?;
        Ok(Tf { layers, norm, h, ffn, maxlen, kc, vc })
    }
}

/// Rotary cos/sin tables [maxlen][HD / 2], fp32 angles rounded to bf16 as the reference casts them.
/// Text-only input gives M-RoPE three equal positions, which is plain RoPE.
fn rotary_tables(maxlen: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = HD / 2;
    let (mut cs, mut sn) = (vec![0f32; maxlen * half], vec![0f32; maxlen * half]);
    for i in 0..half {
        let inv = 1.0 / theta.powf((2 * i) as f32 / HD as f32);
        for p in 0..maxlen {
            let fr = p as f32 * inv;
            cs[p * half + i] = rb(fr.cos());
            sn[p * half + i] = rb(fr.sin());
        }
    }
    (cs, sn)
}

fn check_config(c: &json::Json) -> R<()> {
    let expect: &[(&[&str], f64)] = &[
        (&["talker_config", "hidden_size"], H as f64),
        (&["talker_config", "intermediate_size"], FFN as f64),
        (&["talker_config", "num_attention_heads"], NQ as f64),
        (&["talker_config", "num_key_value_heads"], NK as f64),
        (&["talker_config", "head_dim"], HD as f64),
        (&["talker_config", "vocab_size"], V as f64),
        (&["talker_config", "num_code_groups"], G as f64),
        (&["talker_config", "text_hidden_size"], H as f64),
        (&["talker_config", "text_vocab_size"], TEXT_VOCAB as f64),
        (&["talker_config", "codec_pad_id"], CODEC_PAD as f64),
        (&["talker_config", "codec_bos_id"], CODEC_BOS as f64),
        (&["talker_config", "codec_eos_token_id"], CODEC_EOS as f64),
        (&["talker_config", "codec_think_id"], CODEC_THINK as f64),
        (&["talker_config", "codec_think_bos_id"], CODEC_THINK_BOS as f64),
        (&["talker_config", "codec_think_eos_id"], CODEC_THINK_EOS as f64),
        (&["talker_config", "codec_nothink_id"], CODEC_NOTHINK as f64),
        (&["talker_config", "code_predictor_config", "hidden_size"], PH as f64),
        (&["talker_config", "code_predictor_config", "intermediate_size"], PFFN as f64),
        (&["talker_config", "code_predictor_config", "num_attention_heads"], NQ as f64),
        (&["talker_config", "code_predictor_config", "num_key_value_heads"], NK as f64),
        (&["talker_config", "code_predictor_config", "head_dim"], HD as f64),
        (&["talker_config", "code_predictor_config", "vocab_size"], PV as f64),
        (&["tts_pad_token_id"], TTS_PAD as f64),
        (&["tts_bos_token_id"], TTS_BOS as f64),
        (&["tts_eos_token_id"], TTS_EOS as f64),
    ];
    for (k, want) in [("tts_model_type", "base"), ("tokenizer_type", "qwen3_tts_tokenizer_12hz"), ("tts_model_size", "1b7")] {
        let got = c.get(k).and_then(|j| j.str());
        if got != Some(want) {
            return Err(format!("config.json: {k} is {got:?}, this engine supports Qwen3-TTS-12Hz-1.7B-Base ({want:?})").into());
        }
    }
    for (path, want) in expect {
        let got = path.iter().try_fold(c, |j, k| j.get(k)).and_then(|j| j.num());
        if got != Some(*want) {
            return Err(format!("config.json: {} is {got:?}, this engine supports Qwen3-TTS-12Hz-1.7B ({want})", path.join(".")).into());
        }
    }
    Ok(())
}

/// Sampling settings of the reference generate().
#[derive(Clone, Copy)]
pub struct Sampling {
    pub greedy: bool,
    pub top_k: usize,
    pub temp: f32,
    pub rep_penalty: f32,
    pub sub_greedy: bool,
    pub sub_top_k: usize,
    pub sub_temp: f32,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { greedy: false, top_k: 50, temp: 0.9, rep_penalty: 1.05, sub_greedy: false, sub_top_k: 50, sub_temp: 0.9 }
    }
}

/// Per-slot step state and activations.
struct StepBufs {
    h: Ptr,      // talker hidden of the last position [B, H] (final-normed)
    logits: Ptr, // [B, V]
    plog: Ptr,   // [B, PV]
    pin: Ptr,    // predictor input before projection [2B, H]
    pproj: Ptr,  // projected [2B, PH]
    pout: Ptr,   // predictor output [2B, PH]
    x: Ptr,      // talker input [B, H]
    att_part: Ptr,
    pos: Ptr,      // talker KV position of every slot [B]
    ppos: Ptr,     // predictor positions [PMAX / ...][B]: row j holds j for every slot
    fstep: Ptr,    // frame counter [1] (+ a zero at [1] for the prefill sample)
    stop: Ptr,     // frame count when the slot picked eos, or -1 [B]
    seeds: Ptr,    // [B]
    hist: Ptr,     // first codes seen so far [B, V] bytes
    codes: Ptr,    // [B, maxf + 1, 16]
    tables: Ptr,   // 16 device pointers: the code embedding of every codebook
    trailing: Ptr, // [B, maxtrail, H]
    ntrail: Ptr,   // [B]
    pad: Ptr,      // tts_pad embedding [H]
    force: Ptr,    // verification: reference codes [B, maxf + 1, 16], or 0
    stats: Ptr,    // [2][B][4]: agreement with the forced codes (talker, predictor)
}

pub struct Talker {
    pub g: Gpu,
    talker: Tf,
    pred: Tf,
    text_emb: Ptr,
    text_fc1: Lin,
    text_fc2: Lin,
    codec_emb: Ptr,
    codec_head: Lin,
    pred_emb: Vec<Ptr>,
    pred_head: Vec<Lin>,
    mtp: Lin,
    cos: Ptr,
    sin: Ptr,
    pcos: Ptr,
    psin: Ptr,
    eps: f32,
    sc: Scratch,
    s: StepBufs,
    pf_x: Ptr,
    pf_out: Ptr,
    idb: Ptr,
    pub b: usize,
    pub maxlen: usize,
    pub maxf: usize,
    maxtrail: usize,
    tmax: usize,
    pub sampling: Sampling,
    pad_host: Vec<f32>,
    /// codec_language_id of config.json without the dialects, as the reference lists its languages
    langs: Vec<(String, i32)>,
    /// verification: raw logits of every frame, talker [maxf + 1][B][V] and predictor [maxf][15][B][PV] (bf16)
    dump: Option<(Ptr, Ptr)>,
    dump_f: std::cell::Cell<usize>,
}

impl Talker {
    /// Loads the weights; buffers for `b` slots, a talker KV cache of `maxlen` positions, prompts of up to `tmax`
    /// positions, up to `maxf` frames and `maxtrail` trailing text positions per slot.
    pub fn new(model_dir: &str, b: usize, maxlen: usize, tmax: usize, maxf: usize, maxtrail: usize) -> R<Self> {
        if !(1..=MAX_SLOTS).contains(&b) || !(1..=1 << 16).contains(&maxlen) || !(1..=1 << 14).contains(&tmax) || maxf == 0 {
            return Err(format!("slots must be 1..={MAX_SLOTS}, KV length 1..=65536, prompt length 1..=16384").into());
        }
        let maxlen = maxlen.next_multiple_of(ATT_CH);
        let mut g = Gpu::new()?;
        let cfg = json::parse_json(&std::fs::read(format!("{model_dir}/config.json"))?)?;
        check_config(&cfg)?;
        let num =
            |path: &[&str]| path.iter().try_fold(&cfg, |j, k| j.get(k)).and_then(|j| j.num()).ok_or_else(|| format!("config.json: no {}", path.join(".")));
        let eps = num(&["talker_config", "rms_norm_eps"])? as f32;
        let theta = num(&["talker_config", "rope_theta"])? as f32;
        let ptheta = num(&["talker_config", "code_predictor_config", "rope_theta"])? as f32;
        let layers = num(&["talker_config", "num_hidden_layers"])? as usize;
        let players = num(&["talker_config", "code_predictor_config", "num_hidden_layers"])? as usize;
        let langs: Vec<(String, i32)> = match cfg.get("talker_config").and_then(|t| t.get("codec_language_id")) {
            Some(json::Json::Obj(v)) => v
                .iter()
                .filter(|(k, _)| !k.contains("dialect"))
                .map(|(k, v)| {
                    v.num()
                        .filter(|&n| (0.0..V as f64).contains(&n) && n.fract() == 0.0)
                        .map(|n| (k.clone(), n as i32))
                        .ok_or_else(|| format!("config.json: codec_language_id.{k} is not a code"))
                })
                .collect::<Result<_, _>>()?,
            _ => return Err("config.json: no talker_config.codec_language_id".into()),
        };

        let f = st::File::open(&format!("{model_dir}/model.safetensors"))?;
        let arena = Arena::new(&mut g, f.data_bytes(256))?;
        let mut ld = Loader { f: &f, a: arena };
        let talker = ld.tf(&mut g, "talker.model", layers, H, FFN, b, maxlen)?;
        let pred = ld.tf(&mut g, "talker.code_predictor.model", players, PH, PFFN, b, PMAX)?;
        let text_emb = ld.one(&mut g, "talker.model.text_embedding.weight", &[TEXT_VOCAB, H])?;
        let text_fc1 = ld.lin1(&mut g, "talker.text_projection.linear_fc1", H, H, true)?;
        let text_fc2 = ld.lin1(&mut g, "talker.text_projection.linear_fc2", H, H, true)?;
        let codec_emb = ld.one(&mut g, "talker.model.codec_embedding.weight", &[V, H])?;
        let codec_head = ld.lin1(&mut g, "talker.codec_head", V, H, false)?;
        let mut pred_emb = vec![];
        let mut pred_head = vec![];
        for i in 0..G - 1 {
            pred_emb.push(ld.one(&mut g, &format!("talker.code_predictor.model.codec_embedding.{i}.weight"), &[PV, H])?);
            pred_head.push(ld.lin1(&mut g, &format!("talker.code_predictor.lm_head.{i}"), PV, PH, false)?);
        }
        let mtp = ld.lin1(&mut g, "talker.code_predictor.small_to_mtp_projection", PH, H, true)?;
        ld.a.finish(&g)?;
        drop(f);

        let (cs, sn) = rotary_tables(maxlen, theta);
        let (cos, sin) = (g.upload_new(&cs)?, g.upload_new(&sn)?);
        let (cs, sn) = rotary_tables(PMAX, ptheta);
        let (pcos, psin) = (g.upload_new(&cs)?, g.upload_new(&sn)?);

        let rows = tmax.max(2 * b);
        let sc = Scratch {
            xn: g.alloc_bf16(rows * H)?,
            qkv: g.alloc_bf16(rows * QKV)?,
            att: g.alloc_bf16(rows * QW)?,
            tmp: g.alloc_bf16(rows * H)?,
            gu: g.alloc_bf16(rows * 2 * FFN)?,
            act: g.alloc_bf16(rows * FFN)?,
        };
        let mut tables: Vec<u64> = vec![codec_emb];
        tables.extend(&pred_emb);
        let ppos_host: Vec<i32> = (0..PMAX).flat_map(|j| vec![j as i32; b]).collect();
        let s = StepBufs {
            h: g.alloc_bf16(b * H)?,
            logits: g.alloc_bf16(b * V)?,
            plog: g.alloc_bf16(b * PV)?,
            pin: g.alloc_bf16(2 * b * H)?,
            pproj: g.alloc_bf16(2 * b * PH)?,
            pout: g.alloc_bf16(2 * b * PH)?,
            x: g.alloc_bf16(b * H)?,
            att_part: g.alloc(4 * b * NQ * (maxlen / ATT_CH) * (HD + 2))?,
            pos: g.alloc(4 * b)?,
            ppos: g.upload_new(&ppos_host)?,
            fstep: g.alloc(8)?,
            stop: g.alloc(4 * b)?,
            seeds: g.alloc(4 * b)?,
            hist: g.alloc(b * V)?,
            codes: g.alloc(4 * b * (maxf + 1) * G)?,
            tables: g.upload_new(&tables)?,
            trailing: g.alloc_bf16(b * maxtrail.max(1) * H)?,
            ntrail: g.alloc(4 * b)?,
            pad: g.alloc_bf16(H)?,
            force: 0,
            stats: g.alloc(4 * 2 * b * 4)?,
        };
        let pf_x = g.alloc_bf16(tmax * H)?;
        let pf_out = g.alloc_bf16(tmax * H)?;
        let idb = g.alloc(4 * tmax)?;
        g.sync()?;
        let mut t = Talker {
            g,
            talker,
            pred,
            text_emb,
            text_fc1,
            text_fc2,
            codec_emb,
            codec_head,
            pred_emb,
            pred_head,
            mtp,
            cos,
            sin,
            pcos,
            psin,
            eps,
            sc,
            s,
            pf_x,
            pf_out,
            idb,
            b,
            maxlen,
            maxf,
            maxtrail: maxtrail.max(1),
            tmax,
            sampling: Sampling::default(),
            pad_host: vec![],
            langs,
            dump: None,
            dump_f: std::cell::Cell::new(0),
        };
        let special = t.text_proj(&[TTS_BOS, TTS_EOS, TTS_PAD])?;
        t.pad_host = special[2 * H..].to_vec();
        let pad: Vec<u16> = t.pad_host.iter().map(|&v| f2b(v)).collect();
        t.g.upload(t.s.pad, &pad)?;
        Ok(t)
    }

    /// Rows of an embedding table, as f32 (exact bf16 values).
    fn rows(&self, table: Ptr, ids: &[i32], h: usize) -> R<Vec<f32>> {
        let n = ids.len();
        if n == 0 {
            return Ok(vec![]);
        }
        if n > self.tmax {
            return Err(format!("{n} embedding rows, at most {}", self.tmax).into());
        }
        self.g.upload(self.idb, ids)?;
        self.g.k("embed", (n as u32, 1, 1), 256, 0, &[P(self.sc.xn), I(h as i32), P(table), P(self.idb), I(1), I(h as i32)])?;
        let v = self.g.download_bf16(self.sc.xn, n * h)?;
        Ok(v)
    }

    /// text_projection(text_embedding(ids)): fc1 -> SiLU -> fc2, as f32 (exact bf16 values). One batch, like the reference.
    fn text_proj(&mut self, ids: &[i32]) -> R<Vec<f32>> {
        let n = ids.len();
        if n == 0 {
            return Ok(vec![]);
        }
        if let Some(&id) = ids.iter().find(|&&i| i < 0 || i as usize >= TEXT_VOCAB) {
            return Err(format!("text token {id} is outside the vocabulary").into());
        }
        if n > self.tmax {
            return Err(format!("{n} text tokens, at most {}", self.tmax).into());
        }
        let g = &self.g;
        g.upload(self.idb, ids)?;
        g.k("embed", (n as u32, 1, 1), 256, 0, &[P(self.sc.xn), I(H as i32), P(self.text_emb), P(self.idb), I(1), I(H as i32)])?;
        self.text_fc1.fwd(g, self.sc.xn, H, self.sc.tmp, H, n)?;
        g.k1("silu_inplace", n * H, &[P(self.sc.tmp), L((n * H) as i64)])?;
        self.text_fc2.fwd(g, self.sc.tmp, H, self.pf_x, H, n)?;
        g.download_bf16(self.pf_x, n * H)
    }

    /// The language code for a name of `--language` (case does not matter): None for "auto", as the reference.
    pub fn language(&self, name: &str) -> R<Option<i32>> {
        let n = name.to_lowercase();
        if n == "auto" {
            return Ok(None);
        }
        match self.langs.iter().find(|(k, _)| *k == n) {
            Some(&(_, id)) => Ok(Some(id)),
            None => {
                let mut all: Vec<&str> = self.langs.iter().map(|(k, _)| k.as_str()).collect();
                all.sort();
                Err(format!("language {name:?} is not in this model; use auto or one of {}", all.join(", ")).into())
            }
        }
    }

    /// The talker prompt of the reference generate() for voice cloning with streaming text input
    /// (non_streaming_mode=False): returns (inputs_embeds [L, H], trailing text [N, H]) as f32 (exact bf16 values).
    /// `text_ids` is the tokenised chat string (`<|im_start|>assistant\n...`). With `icl` = (reference transcript
    /// tokens, reference codes [T][16]) the prompt continues the reference recording (ICL mode); without it only the
    /// speaker embedding carries the voice (x_vector_only_mode). `lang` None is the reference's "auto".
    pub fn prompt(&mut self, text_ids: &[i32], icl: Option<(&[i32], &[[i32; G]])>, spk: &[f32], lang: Option<i32>) -> R<(Vec<f32>, Vec<f32>)> {
        if text_ids.len() < 9 || icl.is_some_and(|(r, c)| r.len() < 6 || c.is_empty()) || spk.len() != H {
            return Err("prompt: text, reference transcript or speaker embedding too short".into());
        }
        let add = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| rb(x + y)).collect() };
        let special = self.text_proj(&[TTS_BOS, TTS_EOS, TTS_PAD])?;
        let (bos, eos, pad) = (&special[..H], &special[H..2 * H], &special[2 * H..]);
        let spk: Vec<f32> = spk.iter().map(|&v| rb(v)).collect();
        // codec prefix: think, think_bos, language, think_eos (auto: nothink, think_bos, think_eos), speaker, pad, bos
        let head = match lang {
            Some(l) => vec![CODEC_THINK, CODEC_THINK_BOS, l, CODEC_THINK_EOS],
            None => vec![CODEC_NOTHINK, CODEC_THINK_BOS, CODEC_THINK_EOS],
        };
        let mut codec = self.rows(self.codec_emb, &head, H)?;
        codec.extend(&spk);
        codec.extend(self.rows(self.codec_emb, &[CODEC_PAD, CODEC_BOS], H)?);
        let nc = codec.len() / H; // 7, or 6 for auto
        let role = self.text_proj(&text_ids[..3])?;
        let mut tts_side: Vec<f32> = (0..nc - 2).flat_map(|_| pad.iter().copied()).collect();
        tts_side.extend(bos);
        let mut emb = role;
        emb.extend(add(&tts_side, &codec[..(nc - 1) * H]));
        let Some((ref_ids, ref_code)) = icl else {
            // x-vector only: the first text token against codec bos, the rest of the text (+ tts_eos) trails
            let first = self.text_proj(&text_ids[3..4])?;
            emb.extend(add(&first, &codec[(nc - 1) * H..]));
            let mut trailing = self.text_proj(&text_ids[4..text_ids.len() - 5])?;
            trailing.extend(eos);
            return Ok((emb, trailing));
        };
        // ICL: reference transcript + text (+ tts_eos) against codec bos + reference codes
        let mut tx: Vec<i32> = ref_ids[3..ref_ids.len() - 2].to_vec();
        tx.extend(&text_ids[3..text_ids.len() - 5]);
        let mut text = self.text_proj(&tx)?;
        text.extend(eos);
        let mut cod = self.rows(self.codec_emb, &[CODEC_BOS], H)?;
        let mut groups = vec![];
        for j in 0..G {
            let ids: Vec<i32> = ref_code.iter().map(|c| c[j]).collect();
            groups.push(self.rows(if j == 0 { self.codec_emb } else { self.pred_emb[j - 1] }, &ids, H)?);
        }
        for t in 0..ref_code.len() {
            for c in 0..H {
                cod.push(rb(groups.iter().map(|gr| gr[t * H + c]).sum::<f32>()));
            }
        }
        let (t1, t2) = (text.len() / H, cod.len() / H);
        let trailing = if t1 > t2 {
            emb.extend(add(&text[..t2 * H], &cod));
            text[t2 * H..].to_vec()
        } else {
            let mut padded = text.clone();
            for _ in t1..t2 {
                padded.extend(pad);
            }
            emb.extend(add(&padded, &cod));
            pad.to_vec()
        };
        Ok((emb, trailing))
    }

    /// Full-sequence pass over `rows` tokens of independent sequences of length `seq`; x (residual) is overwritten,
    /// the final-normed result goes to `out`. With `cache`, k/v go to the given slot's cache (seq == rows) or, for
    /// rows = B * seq, to every slot at positions 0..seq.
    #[allow(clippy::too_many_arguments)]
    fn full(&self, tf: &Tf, cos: Ptr, sin: Ptr, x: Ptr, rows: usize, seq: usize, out: Ptr, cache: Option<usize>) -> R<()> {
        let (g, sc, h) = (&self.g, &self.sc, tf.h);
        let r32 = rows as u32;
        let scale = 1.0 / (HD as f32).sqrt();
        g.k("rmsnorm", (r32, 1, 1), 256, 0, &[P(x), P(tf.layers[0].ln1), P(sc.xn), I(h as i32), F(self.eps)])?;
        for (li, l) in tf.layers.iter().enumerate() {
            l.qkv.fwd(g, sc.xn, h, sc.qkv, QKV, rows)?;
            g.k("qk_norm", (r32, (NQ + NK) as u32, 1), HD as u32, 0, &[P(sc.qkv), P(l.qn), P(l.kn), I(NQ as i32), I(NK as i32), I(HD as i32), F(self.eps)])?;
            g.k(
                "rope",
                (r32, (NQ + NK) as u32, 1),
                64,
                0,
                &[P(sc.qkv), P(cos), P(sin), P(0), I(rows as i32), I(seq as i32), I(NQ as i32), I(NK as i32), I(HD as i32)],
            )?;
            match cache {
                Some(slot) => g.k(
                    "kv_write",
                    (seq as u32, 1, NK as u32),
                    128,
                    0,
                    &[
                        P(sc.qkv),
                        P(tf.kc[li] + tf.slot_off(slot)),
                        P(tf.vc[li] + tf.slot_off(slot)),
                        P(0),
                        I(seq as i32),
                        I(NQ as i32),
                        I(NK as i32),
                        I(HD as i32),
                        I(tf.maxlen as i32),
                    ],
                )?,
                None => g.k(
                    "kv_write",
                    (seq as u32, (rows / seq) as u32, NK as u32),
                    128,
                    0,
                    &[P(sc.qkv), P(tf.kc[li]), P(tf.vc[li]), P(0), I(seq as i32), I(NQ as i32), I(NK as i32), I(HD as i32), I(tf.maxlen as i32)],
                )?,
            }
            g.k(
                "attn_full",
                (r32, NQ as u32, 1),
                128,
                ((HD + seq) * 4) as u32,
                &[P(sc.qkv), P(sc.att), I(seq as i32), I(1), I(NQ as i32), I(NK as i32), I(HD as i32), F(scale)],
            )?;
            self.post_attn(tf, li, x, rows, out)?;
        }
        Ok(())
    }

    /// One position for every slot at the positions in `pos` [B] (device).
    fn step_tf(&self, tf: &Tf, cos: Ptr, sin: Ptr, pos: Ptr, x: Ptr, out: Ptr) -> R<()> {
        let (g, sc, h, b) = (&self.g, &self.sc, tf.h, self.b);
        let scale = 1.0 / (HD as f32).sqrt();
        let nsp = tf.maxlen / ATT_CH;
        g.k("rmsnorm", (b as u32, 1, 1), 256, 0, &[P(x), P(tf.layers[0].ln1), P(sc.xn), I(h as i32), F(self.eps)])?;
        for (li, l) in tf.layers.iter().enumerate() {
            l.qkv.fwd(g, sc.xn, h, sc.qkv, QKV, b)?;
            g.k(
                "qk_norm",
                (b as u32, (NQ + NK) as u32, 1),
                HD as u32,
                0,
                &[P(sc.qkv), P(l.qn), P(l.kn), I(NQ as i32), I(NK as i32), I(HD as i32), F(self.eps)],
            )?;
            g.k(
                "rope",
                (b as u32, (NQ + NK) as u32, 1),
                64,
                0,
                &[P(sc.qkv), P(cos), P(sin), P(pos), I(b as i32), I(0), I(NQ as i32), I(NK as i32), I(HD as i32)],
            )?;
            g.k(
                "kv_write",
                (1, b as u32, NK as u32),
                128,
                0,
                &[P(sc.qkv), P(tf.kc[li]), P(tf.vc[li]), P(pos), I(1), I(NQ as i32), I(NK as i32), I(HD as i32), I(tf.maxlen as i32)],
            )?;
            g.k(
                "attn_decode",
                (b as u32, NQ as u32, nsp as u32),
                128,
                0,
                &[P(sc.qkv), P(tf.kc[li]), P(tf.vc[li]), P(self.s.att_part), P(pos), I(NQ as i32), I(NK as i32), I(HD as i32), I(tf.maxlen as i32), F(scale)],
            )?;
            g.k("attn_combine", (b as u32, NQ as u32, 1), HD as u32, 0, &[P(self.s.att_part), P(sc.att), I(NQ as i32), I(HD as i32), I(nsp as i32)])?;
            self.post_attn(tf, li, x, b, out)?;
        }
        Ok(())
    }

    fn post_attn(&self, tf: &Tf, li: usize, x: Ptr, rows: usize, out: Ptr) -> R<()> {
        let (g, sc, h, l) = (&self.g, &self.sc, tf.h, &tf.layers[li]);
        let r32 = rows as u32;
        l.o.fwd(g, sc.att, QW, sc.tmp, h, rows)?;
        g.k("add_rmsnorm", (r32, 1, 1), 256, 0, &[P(x), P(sc.tmp), P(l.ln2), P(sc.xn), I(h as i32), F(self.eps)])?;
        l.gu.fwd(g, sc.xn, h, sc.gu, 2 * tf.ffn, rows)?;
        g.k1("silu_mul", rows * tf.ffn, &[P(sc.gu), P(sc.act), I(rows as i32), I(tf.ffn as i32)])?;
        l.down.fwd(g, sc.act, tf.ffn, sc.tmp, h, rows)?;
        let (w, o) = if li + 1 == tf.layers.len() { (tf.norm, out) } else { (tf.layers[li + 1].ln1, sc.xn) };
        g.k("add_rmsnorm", (r32, 1, 1), 256, 0, &[P(x), P(sc.tmp), P(w), P(o), I(h as i32), F(self.eps)])
    }

    /// Sample with the talker settings into codes[s][frame + tok_ix][0] (frame from `fstep`).
    fn sample_first(&self, fstep: Ptr, tok_ix: i32) -> R<()> {
        let sm = self.sampling;
        let stride = ((self.maxf + 1) * G) as i32;
        self.g.k(
            "sample",
            (self.b as u32, 1, 1),
            1024,
            0,
            &[
                P(self.s.logits),
                I(V as i32),
                I(V as i32),
                P(self.s.hist),
                F(sm.rep_penalty),
                I(PV as i32),
                I(V as i32),
                I(CODEC_EOS),
                I(2),
                I(tok_ix),
                P(fstep),
                I(sm.greedy as i32),
                I(sm.top_k as i32),
                F(sm.temp),
                P(self.s.seeds),
                I(0),
                P(self.s.codes + (4 * tok_ix as usize * G) as u64),
                I(stride),
                I(G as i32),
                P(self.s.stop),
                P(if self.s.force != 0 { self.s.force + (4 * tok_ix as usize * G) as u64 } else { 0 }),
                P(self.s.stats),
            ],
        )
    }

    /// Prefill every slot with its own prompt, then pick the first code of each.
    pub fn prefill(&mut self, prompts: &[(Vec<f32>, Vec<f32>)], seeds: &[u32]) -> R<()> {
        let b = self.b;
        if prompts.len() != b || seeds.len() != b {
            return Err(format!("prefill: {} prompts / {} seeds for {b} slots", prompts.len(), seeds.len()).into());
        }
        let mut pos = vec![0i32; b];
        let mut ntrail = vec![0i32; b];
        for (s, (emb, trail)) in prompts.iter().enumerate() {
            let t = emb.len() / H;
            let nt = trail.len() / H;
            if t == 0 || t > self.tmax || t + self.maxf + 1 > self.maxlen || nt > self.maxtrail {
                return Err(format!("slot {s}: prompt {t} positions + {} frames does not fit (max prompt {}, KV {})", self.maxf, self.tmax, self.maxlen).into());
            }
            let eb: Vec<u16> = emb.iter().map(|&v| f2b(v)).collect();
            self.g.upload(self.pf_x, &eb)?;
            self.full(&self.talker, self.cos, self.sin, self.pf_x, t, t, self.pf_out, Some(s))?;
            self.g.copy(self.s.h + (2 * s * H) as u64, self.pf_out + (2 * (t - 1) * H) as u64, 2 * H)?;
            let tb: Vec<u16> = trail.iter().map(|&v| f2b(v)).collect();
            self.g.upload(self.s.trailing + (2 * s * self.maxtrail * H) as u64, &tb)?;
            pos[s] = t as i32;
            ntrail[s] = nt as i32;
        }
        let g = &self.g;
        self.codec_head.fwd(g, self.s.h, H, self.s.logits, V, b)?;
        self.dump_f.set(0);
        if let Some((td, _)) = self.dump {
            g.copy(td, self.s.logits, 2 * b * V)?;
        }
        g.upload(self.s.pos, &pos)?;
        g.upload(self.s.ntrail, &ntrail)?;
        g.upload(self.s.seeds, seeds)?;
        g.upload(self.s.stop, &vec![-1i32; b])?;
        g.upload(self.s.hist, &vec![0u8; b * V])?;
        g.upload(self.s.fstep, &[0i32, 0])?;
        self.sample_first(self.s.fstep, 0)?;
        g.sync()
    }

    /// One frame for all slots: predictor (15 codes), then the talker step and the next frame's first code.
    /// Pure device work, so it can be captured into a CUDA graph.
    pub fn step(&self) -> R<()> {
        let (g, b, s) = (&self.g, self.b, &self.s);
        let sm = self.sampling;
        let b32 = b as u32;
        let stride = ((self.maxf + 1) * G) as i32;
        let maxf1 = (self.maxf + 1) as i32;
        // predictor: [hidden, first code] -> code 1
        g.k("pred_build", (b32, 1, 1), 256, 0, &[P(s.pin), P(s.h), P(self.codec_emb), P(s.codes), P(s.fstep), I(maxf1), I(H as i32)])?;
        self.mtp.fwd(g, s.pin, H, s.pproj, PH, 2 * b)?;
        self.full(&self.pred, self.pcos, self.psin, s.pproj, 2 * b, 2, s.pout, None)?;
        for j in 1..G {
            if j > 1 {
                g.k("code_embed", (b32, 1, 1), 256, 0, &[P(s.pin), P(self.pred_emb[j - 2]), P(s.codes), P(s.fstep), I(maxf1), I(j as i32 - 1), I(H as i32)])?;
                self.mtp.fwd(g, s.pin, H, s.pproj, PH, b)?;
                let ppos = s.ppos + (4 * j * b) as u64;
                self.step_tf(&self.pred, self.pcos, self.psin, ppos, s.pproj, s.pout)?;
                self.pred_head[j - 1].fwd(g, s.pout, PH, s.plog, PV, b)?;
            } else {
                self.pred_head[0].fwd(g, s.pout + (2 * PH) as u64, 2 * PH, s.plog, PV, b)?;
            }
            if let Some((_, pd)) = self.dump {
                g.copy(pd + (2 * ((self.dump_f.get() * (G - 1) + j - 1) * b * PV)) as u64, s.plog, 2 * b * PV)?;
            }
            g.k(
                "sample",
                (b32, 1, 1),
                1024,
                0,
                &[
                    P(s.plog),
                    I(PV as i32),
                    I(PV as i32),
                    P(0),
                    F(1.0),
                    I(0),
                    I(0),
                    I(-1),
                    I(0),
                    I(0),
                    P(s.fstep),
                    I(sm.sub_greedy as i32),
                    I(sm.sub_top_k as i32),
                    F(sm.sub_temp),
                    P(s.seeds),
                    I(j as i32),
                    P(s.codes + (4 * j) as u64),
                    I(stride),
                    I(G as i32),
                    P(s.stop),
                    P(if s.force != 0 { s.force + (4 * j) as u64 } else { 0 }),
                    P(s.stats + (16 * b) as u64),
                ],
            )?;
        }
        // talker: sum of the frame's code embeddings + text -> next first code
        g.k(
            "frame_in",
            (b32, 1, 1),
            256,
            0,
            &[P(s.x), P(s.tables), P(s.codes), P(s.fstep), I(maxf1), P(s.trailing), P(s.ntrail), I(self.maxtrail as i32), P(s.pad), I(H as i32)],
        )?;
        self.step_tf(&self.talker, self.cos, self.sin, s.pos, s.x, s.h)?;
        self.codec_head.fwd(g, s.h, H, s.logits, V, b)?;
        if let Some((td, _)) = self.dump {
            let f = self.dump_f.get() + 1;
            g.copy(td + (2 * f * b * V) as u64, s.logits, 2 * b * V)?;
            self.dump_f.set(f);
        }
        self.sample_first(s.fstep, 1)?;
        g.k("advance", (1, 1, 1), b.next_multiple_of(32) as u32, 0, &[P(s.pos), P(s.fstep), I(b as i32)])
    }

    /// Runs frames until every slot picked eos or `maxf` frames; returns the frame count of every slot.
    pub fn decode(&mut self, graph: bool) -> R<Vec<usize>> {
        if graph && self.dump.is_some() {
            return Err("decode: the logit dump needs decode(false)".into());
        }
        let mut cg = None;
        if graph {
            self.g.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            self.step()?;
            cg = self.g.stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
        }
        let mut stops = self.g.download::<i32>(self.s.stop, self.b)?;
        for _ in 0..self.maxf {
            if stops.iter().all(|&s| s >= 0) {
                break;
            }
            match &cg {
                Some(gr) => gr.launch()?,
                None => self.step()?,
            }
            stops = self.g.download::<i32>(self.s.stop, self.b)?;
        }
        Ok(stops.iter().map(|&s| if s >= 0 { s as usize } else { self.maxf }).collect())
    }

    /// The first `lens[s]` frames of every slot, [n][16].
    pub fn codes(&self, lens: &[usize]) -> R<Vec<Vec<[i32; G]>>> {
        let all = self.g.download::<i32>(self.s.codes, self.b * (self.maxf + 1) * G)?;
        Ok(lens.iter().enumerate().map(|(s, &n)| (0..n).map(|f| std::array::from_fn(|j| all[(s * (self.maxf + 1) + f) * G + j])).collect()).collect())
    }

    /// Verification: take these codes [B][frames][16] instead of the picks (frame `frames` of each slot gets eos);
    /// `agreement` then tells how often our picks matched.
    pub fn force(&mut self, codes: &[Vec<[i32; G]>]) -> R<()> {
        let n = (self.maxf + 1) * G;
        let mut v = vec![0i32; self.b * n];
        for (s, c) in codes.iter().enumerate() {
            for (fi, fr) in c.iter().enumerate().take(self.maxf) {
                v[s * n + fi * G..s * n + fi * G + G].copy_from_slice(fr);
            }
            v[s * n + c.len().min(self.maxf) * G] = CODEC_EOS;
        }
        if self.s.force == 0 {
            self.s.force = self.g.alloc(4 * self.b * n)?;
        }
        self.g.upload(self.s.force, &v)?;
        self.g.upload(self.s.stats, &vec![0f32; 2 * self.b * 4])
    }

    /// Verification: keep the raw logits of every frame (see `dump`), read back with `dumped`.
    pub fn dump_on(&mut self) -> R<()> {
        if self.dump.is_none() {
            let td = self.g.alloc_bf16((self.maxf + 1) * self.b * V)?;
            let pd = self.g.alloc_bf16(self.maxf * (G - 1) * self.b * PV)?;
            self.dump = Some((td, pd));
        }
        Ok(())
    }

    /// Raw logits of slot `s` for `frames` frames: talker [frames + 1][V], predictor [frames][15][PV].
    pub fn dumped(&self, s: usize, frames: usize) -> R<(Vec<f32>, Vec<f32>)> {
        let (td, pd) = self.dump.ok_or("no dump")?;
        let b = self.b;
        let t = self.g.download_bf16(td, (self.maxf + 1) * b * V)?;
        let p = self.g.download_bf16(pd, self.maxf * (G - 1) * b * PV)?;
        let tv = (0..=frames.min(self.maxf)).flat_map(|f| t[(f * b + s) * V..(f * b + s + 1) * V].to_vec()).collect();
        let pv = (0..frames.min(self.maxf))
            .flat_map(|f| (0..G - 1).flat_map(|j| p[((f * (G - 1) + j) * b + s) * PV..((f * (G - 1) + j) * b + s + 1) * PV].to_vec()).collect::<Vec<_>>())
            .collect();
        Ok((tv, pv))
    }

    /// Back to sampling: frees the forced codes.
    pub fn force_off(&mut self) -> R<()> {
        if self.s.force != 0 {
            self.g.free(self.s.force, 4 * self.b * (self.maxf + 1) * G)?;
            self.s.force = 0;
        }
        Ok(())
    }

    /// [talker, predictor] x [matches, picks, max gap, sum of gaps] of slot 0.
    pub fn agreement(&self) -> R<[[f32; 4]; 2]> {
        let v = self.g.download::<f32>(self.s.stats, 2 * self.b * 4)?;
        Ok([v[..4].try_into().unwrap(), v[4 * self.b..4 * self.b + 4].try_into().unwrap()])
    }

    #[allow(dead_code)]
    pub fn pad_embed(&self) -> &[f32] {
        &self.pad_host
    }
}
