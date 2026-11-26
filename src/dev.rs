//! Checks against the PyTorch reference (scripts/trace.py and friends), run on the GPU machine:
//!   kyukancho dev tok MODEL_DIR TEXTS.json REF.json   token ids vs transformers for {name: text} / {name: ids}
//!   kyukancho dev talker MODEL_DIR TRACE_DIR [LANGUAGE [xvec]]  prompt and greedy codes vs scripts/trace.py
//!                                                     (LANGUAGE as given to trace.py, default japanese; xvec: --x-vector-only)
//!   kyukancho dev codec MODEL_DIR TRACE_DIR           decoded audio vs scripts/trace_codec.py (fp32)
//!   kyukancho dev voice MODEL_DIR TRACE_DIR [REF.wav] voice prompt vs scripts/trace_voice.py (fp32)
//!   kyukancho dev dist MODEL_DIR DIST.safetensors...  sampling distributions vs scripts/trace_sample.py
//!   kyukancho dev say MODEL_DIR TRACE_DIR OUT SEEDS   sample every trace text with the trace's voice -> OUT/<name>-s<seed>.wav
//!   kyukancho dev sampler DIST.safetensors...         the GPU sampler's frequencies vs the reference's code predictor scores
use crate::gpu::R;
use crate::json::{Json, parse_json};
use crate::st;
use crate::talker::{self, G, H, PV, Talker, V};
use crate::tok::Tok;

/// codec_language_id.japanese: the traces of `say` and `dist` are Japanese
const JAPANESE: i32 = 2058;

pub fn main(a: &[String]) -> R<()> {
    match a.first().map(String::as_str) {
        Some("tok") if a.len() == 4 => tok(&a[1], &a[2], &a[3]),
        Some("talker") if (3..=5).contains(&a.len()) => {
            talker_check(&a[1], &a[2], a.get(3).map_or("japanese", |s| s.as_str()), a.get(4).is_some_and(|s| s == "xvec"))
        }
        Some("codec") if a.len() == 3 => codec_check(&a[1], &a[2]),
        Some("voice") if a.len() == 3 || a.len() == 4 => voice_check(&a[1], &a[2], a.get(3).map(|s| s.as_str())),
        Some("dist") if a.len() >= 3 => dist_check(&a[1], &a[2..]),
        Some("say") if a.len() == 5 => say(&a[1], &a[2], &a[3], &a[4]),
        Some("sampler") => sampler_check(&a[1..]),
        _ => Err("dev: tok | talker | codec | voice | dist | say (see src/dev.rs)".into()),
    }
}

fn obj(path: &str) -> R<Vec<(String, Json)>> {
    match parse_json(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)? {
        Json::Obj(v) => Ok(v),
        _ => Err(format!("{path}: not an object").into()),
    }
}

fn tok(model: &str, texts: &str, refs: &str) -> R<()> {
    let t = Tok::load(model)?;
    let refs = obj(refs)?;
    let (mut ok, mut bad) = (0, 0);
    for (name, text) in obj(texts)? {
        let Some(want) = refs.iter().find(|(n, _)| *n == name).and_then(|(_, j)| j.uints()) else { continue };
        let got = t.encode(text.str().ok_or("text not a string")?)?;
        if got.iter().map(|&i| i as usize).eq(want.iter().copied()) {
            ok += 1;
        } else {
            bad += 1;
            if bad <= 10 {
                println!("NG {name}: {:?}\n   want {want:?}\n   got  {got:?}", text.str().unwrap());
            }
        }
    }
    println!("tok: {ok} same, {bad} different");
    if bad > 0 { Err("tokenizer differs".into()) } else { Ok(()) }
}

/// (max |a - b|, number of elements that differ)
fn diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    a.iter().zip(b).fold((0f32, 0), |(m, n), (x, y)| ((x - y).abs().max(m), n + (x != y) as usize))
}

fn talker_check(model: &str, trace: &str, language: &str, xvec: bool) -> R<()> {
    let tk = Tok::load(model)?;
    let voice = st::File::open(&format!("{trace}/voice.safetensors"))?;
    let (rc, shape) = voice.i32s("ref_code")?;
    let ref_code: Vec<[i32; G]> = rc.chunks(G).map(|c| c.try_into().unwrap()).collect();
    let (spk, _) = voice.f32s("spk_emb")?;
    println!("voice: {} reference frames ({shape:?})", ref_code.len());
    let tj = obj(&format!("{trace}/tokens.json"))?;
    let texts = match tj.iter().find(|(k, _)| k == "texts") {
        Some((_, Json::Obj(v))) => v.clone(),
        _ => return Err("tokens.json: no texts".into()),
    };
    let ref_text = texts.iter().find(|(k, _)| k == "ref").and_then(|(_, v)| v.str()).ok_or("tokens.json: no ref text")?;
    let ref_ids = tk.encode(&format!("<|im_start|>assistant\n{ref_text}<|im_end|>\n"))?;
    let mut t = Talker::new(model, 1, 4096, 2048, 600, 1024)?;
    t.sampling.greedy = true;
    t.sampling.sub_greedy = true;
    let lang = t.language(language)?;
    let icl = if xvec { None } else { Some((ref_ids.as_slice(), ref_code.as_slice())) };
    for (name, text) in &texts {
        if name == "ref" {
            continue;
        }
        let f = st::File::open(&format!("{trace}/{name}.safetensors"))?;
        let ids = tk.encode(&format!("<|im_start|>assistant\n{}<|im_end|>\n<|im_start|>assistant\n", text.str().unwrap()))?;
        let (want_ids, _) = f.i32s("ids")?;
        let (emb, trail) = t.prompt(&ids, icl, &spk, lang)?;
        let (we, _) = f.f32s("inputs_embeds")?;
        let (wt, _) = f.f32s("trailing")?;
        let (de, ne) = if we.len() == emb.len() { diff(&emb, &we) } else { (f32::NAN, usize::MAX) };
        let (dt, nt) = if wt.len() == trail.len() { diff(&trail, &wt) } else { (f32::NAN, usize::MAX) };
        println!(
            "{name}: ids {} | prompt {} rows (ref {}) max diff {de} in {ne} | trailing {} rows (ref {}) max diff {dt} in {nt}",
            if ids == want_ids { "same" } else { "DIFFERENT" },
            emb.len() / H,
            we.len() / H,
            trail.len() / H,
            wt.len() / H
        );
        let (wc, _) = f.i32s("codes")?;
        let want: Vec<[i32; G]> = wc.chunks(G).map(|c| c.try_into().unwrap()).collect();
        // teacher forcing: the reference codes as context, our greedy pick compared at every position
        t.force(std::slice::from_ref(&want))?;
        t.prefill(&[(emb.clone(), trail.clone())], &[0])?;
        let lens = t.decode(true)?;
        let [ta, pa] = t.agreement()?;
        println!(
            "   forced: {} frames | first code {}/{} same (max gap {:.3}) | codes 1-15 {}/{} same (max gap {:.3}, mean {:.4})",
            lens[0],
            ta[0],
            ta[1],
            ta[2],
            pa[0],
            pa[1],
            pa[2],
            pa[3] / pa[1].max(1.0)
        );
        t.force_off()?;
        t.prefill(&[(emb, trail)], &[0])?;
        let t0 = std::time::Instant::now();
        let lens = t.decode(true)?;
        let codes = &t.codes(&lens)?[0];
        let first = codes.iter().zip(&want).position(|(a, b)| a != b);
        let same_frames = first.unwrap_or(codes.len().min(want.len()));
        println!(
            "   codes: {} frames (ref {}), identical for the first {same_frames}{} ({:.2}s)",
            codes.len(),
            want.len(),
            match first {
                Some(i) => format!("; frame {i}: {:?} vs {:?}", &codes[i][..6], &want[i][..6]),
                None => String::new(),
            },
            t0.elapsed().as_secs_f32()
        );
    }
    Ok(())
}

fn codec_check(model: &str, trace: &str) -> R<()> {
    let mut g = crate::gpu::Gpu::new()?;
    let c = crate::codec::Codec::new(&mut g, &format!("{model}/speech_tokenizer"))?;
    let voice = st::File::open(&format!("{trace}/voice.safetensors"))?;
    let (rc, _) = voice.i32s("ref_code")?;
    for name in ["short", "num", "mid", "long"] {
        let f = st::File::open(&format!("{trace}/{name}.safetensors"))?;
        let suffix = std::env::var("CODEC_REF").unwrap_or_else(|_| "codec".into());
        let r = st::File::open(&format!("{trace}/{name}.{suffix}.safetensors"))?;
        let (cc, _) = f.i32s("codes")?;
        let codes: Vec<[i32; G]> = rc.iter().chain(&cc).copied().collect::<Vec<_>>().chunks(G).map(|c| c.try_into().unwrap()).collect();
        let t0 = std::time::Instant::now();
        let w = c.decode(&mut g, &codes)?;
        let dt = t0.elapsed().as_secs_f32();
        let (want, _) = r.f32s("wav")?;
        let (m, _) = if w.len() == want.len() { diff(&w, &want) } else { (f32::NAN, 0) };
        let err: f64 = w.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let sig: f64 = want.iter().map(|&a| (a as f64).powi(2)).sum();
        println!("{name}: {} samples (ref {}), max diff {m:.2e}, SNR {:.1} dB ({dt:.2}s)", w.len(), want.len(), 10.0 * (sig / err.max(1e-30)).log10());
    }
    Ok(())
}

fn say(model: &str, trace: &str, out: &str, seeds: &str) -> R<()> {
    let tk = Tok::load(model)?;
    let voice = st::File::open(&format!("{trace}/voice.safetensors"))?;
    let (rc, _) = voice.i32s("ref_code")?;
    let ref_code: Vec<[i32; G]> = rc.chunks(G).map(|c| c.try_into().unwrap()).collect();
    let (spk, _) = voice.f32s("spk_emb")?;
    let tj = obj(&format!("{trace}/tokens.json"))?;
    let texts = match tj.iter().find(|(k, _)| k == "texts") {
        Some((_, Json::Obj(v))) => v.clone(),
        _ => return Err("tokens.json: no texts".into()),
    };
    let ref_text = texts.iter().find(|(k, _)| k == "ref").and_then(|(_, v)| v.str()).ok_or("no ref text")?.to_string();
    let texts: Vec<(String, String)> = texts.into_iter().filter(|(k, _)| k != "ref").map(|(k, v)| (k, v.str().unwrap().to_string())).collect();
    let seeds: Vec<u32> = seeds.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
    let ref_ids = tk.encode(&format!("<|im_start|>assistant\n{ref_text}<|im_end|>\n"))?;
    let jobs: Vec<(usize, u32)> = (0..texts.len()).flat_map(|i| seeds.iter().map(move |&s| (i, s))).collect();
    let t0 = std::time::Instant::now();
    let mut t = Talker::new(model, jobs.len(), 2048 + 1200, 2048, 1200, 1024)?;
    let mut codec = crate::codec::Codec::new(&mut t.g, &format!("{model}/speech_tokenizer"))?;
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f32());
    let t1 = std::time::Instant::now();
    let mut prompts = vec![];
    for &(i, _) in &jobs {
        let ids = tk.encode(&format!("<|im_start|>assistant\n{}<|im_end|>\n<|im_start|>assistant\n", texts[i].1))?;
        prompts.push(t.prompt(&ids, Some((&ref_ids, &ref_code)), &spk, Some(JAPANESE))?);
    }
    let sd: Vec<u32> = jobs.iter().map(|j| j.1).collect();
    t.prefill(&prompts, &sd)?;
    let lens = t.decode(true)?;
    let tg = t1.elapsed().as_secs_f32();
    let codes = t.codes(&lens)?;
    let t2 = std::time::Instant::now();
    std::fs::create_dir_all(out)?;
    let mut audio = 0.0;
    for (k, &(i, seed)) in jobs.iter().enumerate() {
        let all: Vec<[i32; G]> = ref_code.iter().chain(&codes[k]).copied().collect();
        let w = codec.decode(&mut t.g, &all)?;
        let cut = (ref_code.len() as f64 / all.len().max(1) as f64 * w.len() as f64) as usize;
        audio += (w.len() - cut) as f64 / 24000.0;
        crate::audio::write_wav(&format!("{out}/{}-s{seed}.wav", texts[i].0), &w[cut..], 24000, true)?;
    }
    let _ = &mut codec;
    println!("{} takes, {:.1}s of audio: talker {tg:.1}s, decode {:.1}s, frames {:?}", jobs.len(), audio, t2.elapsed().as_secs_f32(), lens);
    Ok(())
}

fn voice_check(model: &str, trace: &str, ref_wav: Option<&str>) -> R<()> {
    let r = st::File::open(&format!("{trace}/voice32.safetensors"))?;
    let (mut wav, _) = r.f32s("wav")?;
    if let Some(p) = ref_wav {
        let (y, sr) = crate::audio::read_wav(p)?;
        let ours = crate::audio::resample(&y, sr, crate::voice::SR)?;
        let (m, _) = if ours.len() == wav.len() { diff(&ours, &wav) } else { (f32::NAN, 0) };
        println!("resample {sr} -> 24000: {} samples (ref {}), max diff {m:.2e}", ours.len(), wav.len());
        wav = ours;
    }
    let t0 = std::time::Instant::now();
    let mel = crate::voice::mel(&wav);
    let (want, _) = r.f32s("mel")?;
    let (m, _) = if mel.len() == want.len() { diff(&mel, &want) } else { (f32::NAN, 0) };
    println!("mel: {} values (ref {}), max diff {m:.2e} ({:.2}s)", mel.len(), want.len(), t0.elapsed().as_secs_f32());
    let mut g = crate::gpu::Gpu::new()?;
    let mf = st::File::open(&format!("{model}/model.safetensors"))?;
    let ecapa = crate::voice::Ecapa::new(&mut g, &mf)?;
    let t1 = std::time::Instant::now();
    let spk = ecapa.embed(&mut g, &want)?;
    let (ws, _) = r.f32s("spk_emb")?;
    let cos =
        spk.iter().zip(&ws).map(|(a, b)| a * b).sum::<f32>() / (spk.iter().map(|a| a * a).sum::<f32>().sqrt() * ws.iter().map(|a| a * a).sum::<f32>().sqrt());
    println!("speaker embedding (ref mel): max diff {:.2e}, cosine {cos:.7} ({:.2}s)", diff(&spk, &ws).0, t1.elapsed().as_secs_f32());
    let spk2 = ecapa.embed(&mut g, &mel)?;
    println!("speaker embedding (our mel): max diff {:.2e}", diff(&spk2, &ws).0);
    let sf = st::File::open(&format!("{model}/speech_tokenizer/model.safetensors"))?;
    let enc = crate::voice::CodecEnc::new(&mut g, &sf)?;
    let t2 = std::time::Instant::now();
    let codes = enc.encode(&mut g, &wav)?;
    let (wc, sh) = r.i32s("codes")?;
    let n = sh[0].min(codes.len());
    let same: Vec<usize> = (0..G).map(|q| (0..n).filter(|&t| codes[t][q] == wc[t * G + q]).count()).collect();
    println!("codes: {} frames (ref {}), same per codebook {same:?} ({:.2}s)", codes.len(), sh[0], t2.elapsed().as_secs_f32());
    Ok(())
}

/// Talker or predictor scores as generate() processes them -> probabilities.
fn process(raw: &[f32], hist: Option<(&[i32], usize)>, temp: f32, topk: usize) -> Vec<f64> {
    let mut l: Vec<f32> = raw.to_vec();
    if let Some((seen, frame)) = hist {
        let mut done = vec![false; l.len()];
        for &c in seen {
            let c = c as usize;
            if !done[c] {
                done[c] = true;
                l[c] = if l[c] < 0.0 { l[c] * 1.05 } else { l[c] / 1.05 };
            }
        }
        for (v, x) in l.iter_mut().enumerate() {
            if (2048..3072).contains(&v) && v != talker::CODEC_EOS as usize {
                *x = f32::NEG_INFINITY;
            }
        }
        if frame < 2 {
            l[talker::CODEC_EOS as usize] = f32::NEG_INFINITY;
        }
    }
    for x in l.iter_mut() {
        *x /= temp;
    }
    let mut sorted = l.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let kth = sorted[topk - 1];
    let mx = sorted[0] as f64;
    let e: Vec<f64> = l.iter().map(|&x| if x >= kth && x > f32::NEG_INFINITY { (x as f64 - mx).exp() } else { 0.0 }).collect();
    let sum: f64 = e.iter().sum();
    e.into_iter().map(|v| v / sum).collect()
}

fn softmax_scores(sc: &[f32]) -> Vec<f64> {
    let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = sc.iter().map(|&x| if x > f32::NEG_INFINITY { (x as f64 - mx).exp() } else { 0.0 }).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

#[derive(Default)]
struct DistStats {
    n: usize,
    tv: f64,
    tv_max: f64,
    kl: f64,     // mean of log p_py(x) - log p_rs(x) over Python's samples x (a Monte-Carlo KL(py || rs))
    miss: usize, // Python's sample outside our top-k
    logit_max: f32,
    proc_tv: f64, // our processing of Python's raw logits vs Python's own scores
}

impl DistStats {
    fn add(&mut self, py_raw: &[f32], rs_raw: &[f32], py_scores: &[f32], x: usize, hist: Option<(&[i32], usize)>, topk: usize) {
        let pp = process(py_raw, hist, 0.9, topk);
        let pr = process(rs_raw, hist, 0.9, topk);
        let ps = softmax_scores(py_scores);
        let tv: f64 = pp.iter().zip(&pr).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0;
        self.proc_tv = self.proc_tv.max(pp.iter().zip(&ps).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0);
        self.n += 1;
        self.tv += tv;
        self.tv_max = self.tv_max.max(tv);
        if pr[x] > 0.0 {
            self.kl += pp[x].ln() - pr[x].ln();
        } else {
            self.miss += 1;
        }
        self.logit_max = self.logit_max.max(diff(py_raw, rs_raw).0);
    }
    fn line(&self, name: &str) -> String {
        format!(
            "{name}: {} steps, TV mean {:.4} max {:.3}, KL(py||rs) {:+.4} nats/step, outside top-k {}, raw logit max diff {:.3}, processing check (TV) {:.1e}",
            self.n,
            self.tv / self.n as f64,
            self.tv_max,
            self.kl / (self.n - self.miss).max(1) as f64,
            self.miss,
            self.logit_max,
            self.proc_tv
        )
    }
}

fn dist_check(model: &str, files: &[String]) -> R<()> {
    let tk = Tok::load(model)?;
    let b: usize = std::env::var("KYU_DIST_B").ok().and_then(|v| v.parse().ok()).unwrap_or(1); // slots (1: gemv, 16: cuBLAS)
    let mut t = Talker::new(model, b, 2048 + 1200, 2048, 1200, 1024)?;
    t.dump_on()?;
    let (mut all_t, mut all_p) = (DistStats::default(), DistStats::default());
    for path in files {
        let f = st::File::open(path)?;
        let meta = obj(&path.replace(".safetensors", ".json"))?;
        let get = |k: &str| meta.iter().find(|(n, _)| n == k).and_then(|(_, v)| v.str()).map(str::to_string).ok_or(format!("{path}: no {k}"));
        let (text, ref_text) = (get("text")?, get("ref_text")?);
        let (first, _) = f.i32s("first")?;
        let (rest, _) = f.i32s("rest")?;
        let (tl, _) = f.f32s("t_logits")?;
        let (ts, _) = f.f32s("t_scores")?;
        let (pl, _) = f.f32s("p_logits")?;
        let (pscores, _) = f.f32s("p_scores")?;
        let (rc, _) = f.i32s("ref_code")?;
        let ref_code: Vec<[i32; G]> = rc.chunks(G).map(|c| c.try_into().unwrap()).collect();
        let (spk, _) = f.f32s("spk_emb")?;
        let n = rest.len() / (G - 1);
        let codes: Vec<[i32; G]> = (0..n).map(|i| std::array::from_fn(|j| if j == 0 { first[i] } else { rest[i * (G - 1) + j - 1] })).collect();
        let ref_ids = tk.encode(&format!("<|im_start|>assistant\n{ref_text}<|im_end|>\n"))?;
        let ids = tk.encode(&format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"))?;
        let pr = t.prompt(&ids, Some((&ref_ids, &ref_code)), &spk, Some(JAPANESE))?;
        t.force(&vec![codes.clone(); b])?;
        t.prefill(&vec![pr; b], &vec![7; b])?;
        let lens = t.decode(false)?;
        let (rt, rp) = t.dumped(0, n)?;
        // KYU_DIST_B=16: our 16-slot run (cuBLAS instead of gemv) in place of PyTorch, against our 1-slot run
        let (tl, pl) = if b > 1 {
            let mut t1 = Talker::new(model, 1, 2048 + 1200, 2048, 1200, 1024)?;
            t1.dump_on()?;
            let pr1 = t1.prompt(&ids, Some((&ref_ids, &ref_code)), &spk, Some(JAPANESE))?;
            t1.force(std::slice::from_ref(&codes))?;
            t1.prefill(&[pr1], &[7])?;
            t1.decode(false)?;
            t1.dumped(0, n)?
        } else {
            (tl, pl)
        };
        let (mut st_t, mut st_p) = (DistStats::default(), DistStats::default());
        let frames = (tl.len() / V).min(n + 1);
        for fr in 0..frames {
            let x = first[fr] as usize;
            for s in [&mut st_t, &mut all_t] {
                s.add(&tl[fr * V..(fr + 1) * V], &rt[fr * V..(fr + 1) * V], &ts[fr * V..(fr + 1) * V], x, Some((&first[..fr], fr)), 50);
            }
        }
        for fr in 0..n {
            for j in 0..G - 1 {
                let o = (fr * (G - 1) + j) * PV;
                let x = rest[fr * (G - 1) + j] as usize;
                for s in [&mut st_p, &mut all_p] {
                    s.add(&pl[o..o + PV], &rp[o..o + PV], &pscores[o..o + PV], x, None, 50);
                }
            }
        }
        let name = path.rsplit('/').next().unwrap();
        println!("{name}: {n} frames (ours stopped at {})", lens[0]);
        println!("  {}", st_t.line("talker"));
        println!("  {}", st_p.line("predictor"));
    }
    t.force_off()?;
    println!("all  {}", all_t.line("talker"));
    println!("all  {}", all_p.line("predictor"));
    Ok(())
}

/// Draws `rounds` x 1024 samples from one logits row with the engine's sampler (code predictor settings) and returns
/// the frequency of every id.
fn sampler_freq(g: &mut crate::gpu::Gpu, row: &[f32], rounds: usize) -> R<Vec<f64>> {
    use crate::gpu::{A::*, f2b};
    const B: usize = 1024;
    let v = row.len();
    let bf: Vec<u16> = (0..B).flat_map(|_| row.iter().map(|&x| f2b(x))).collect();
    let logits = g.upload_new(&bf)?;
    let seeds = g.upload_new(&(0..B as u32).collect::<Vec<_>>())?;
    let out = g.upload_new(&vec![0i32; B])?;
    let stop = g.upload_new(&vec![-1i32; B])?;
    let fstep = g.upload_new(&[0i32])?;
    let sm = talker::Sampling::default();
    let mut n = vec![0f64; v];
    for r in 0..rounds {
        g.upload(fstep, &[r as i32])?;
        g.k(
            "sample",
            (B as u32, 1, 1),
            1024,
            0,
            &[
                P(logits),
                I(v as i32),
                I(v as i32),
                P(0),
                F(1.0),
                I(0),
                I(0),
                I(-1),
                I(0),
                I(0),
                P(fstep),
                I(0),
                I(sm.sub_top_k as i32),
                F(sm.sub_temp),
                P(seeds),
                I(1),
                P(out),
                I(1),
                I(0),
                P(stop),
                P(0),
                P(0),
            ],
        )?;
        for t in g.download::<i32>(out, B)? {
            n[t as usize] += 1.0;
        }
    }
    let total = (rounds * B) as f64;
    Ok(n.into_iter().map(|c| c / total).collect())
}

fn sampler_check(files: &[String]) -> R<()> {
    let mut g = crate::gpu::Gpu::new()?;
    // a synthetic row: 51 ids tie at the top, so top-k 50 keeps all 51
    let mut row = vec![-3.0f32; PV];
    row[..51].fill(1.0);
    let f = sampler_freq(&mut g, &row, 64)?;
    println!("51 tied ids: id 50 drawn {:.4} (expected {:.4}), ids outside the 51: {:.4}", f[50], 1.0 / 51.0, f[51..].iter().sum::<f64>());
    // real rows: the reference's raw code predictor logits and its processed scores, rows where ties keep more than k
    let (mut tv_sum, mut noise_sum, mut rows) = (0.0, 0.0, 0);
    for path in files {
        let st = st::File::open(path)?;
        let (pl, _) = st.f32s("p_logits")?;
        let (ps, _) = st.f32s("p_scores")?;
        for (raw, sc) in pl.chunks(PV).zip(ps.chunks(PV)).filter(|(_, sc)| sc.iter().filter(|x| x.is_finite()).count() > 50).step_by(40).take(8) {
            let want = softmax_scores(sc);
            let got = sampler_freq(&mut g, raw, 64)?;
            let tv: f64 = 0.5 * want.iter().zip(&got).map(|(a, b)| (a - b).abs()).sum::<f64>();
            let noise: f64 = 0.5 * want.iter().map(|p| (2.0 / std::f64::consts::PI * p * (1.0 - p) / 65536.0).sqrt()).sum::<f64>();
            let outside: f64 = got.iter().zip(&want).filter(|(_, w)| **w == 0.0).map(|(g, _)| g).sum();
            println!(
                "{}: kept {} | TV {tv:.4} (sampling noise about {noise:.4}) | drawn outside the reference's set {outside:.4}",
                path.rsplit('/').next().unwrap_or(path),
                sc.iter().filter(|x| x.is_finite()).count()
            );
            tv_sum += tv;
            noise_sum += noise;
            rows += 1;
        }
    }
    if rows > 0 {
        println!("{rows} rows: mean TV {:.4}, mean sampling noise {:.4}", tv_sum / rows as f64, noise_sum / rows as f64);
    }
    Ok(())
}
