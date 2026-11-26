//! The command line: clone the voice of a recording and read one or more texts, one take per seed.
use crate::audio;
use crate::codec::Codec;
use crate::gpu::R;
use crate::json::{self, Json};
use crate::talker::{G, Talker};
use crate::tok::Tok;
use crate::{st, voice};

pub const USAGE: &str = "usage: kyukancho --model DIR --ref REF.wav [--ref-text TEXT] (--text TEXT --out FILE.wav | --texts FILE.json --out-dir DIR)
                 [--prefix STR] [--seeds 1,2,...] [--language auto] [--batch 16] [--max-frames N] [--trim] [--float] [--quiet]
       kyukancho dev <check> ...      (checks against the reference implementation, see src/dev.rs)";

const MAX_SEEDS: usize = 256;
const MAX_FRAMES: usize = 8192; // max_new_tokens of the model's generation_config.json

#[derive(Debug, PartialEq)]
pub struct Args {
    pub model: String,
    pub ref_wav: String,
    pub ref_text: Option<String>,
    pub text: Option<String>,
    pub out: Option<String>,
    pub texts: Option<String>,
    pub out_dir: Option<String>,
    pub prefix: String,
    pub seeds: Vec<u32>,
    pub language: String,
    pub batch: usize,
    pub max_frames: Option<usize>,
    pub trim: bool,
    pub float: bool,
    pub quiet: bool,
}

pub fn parse(a: &[String]) -> R<Args> {
    let mut o = Args {
        model: String::new(),
        ref_wav: String::new(),
        ref_text: None,
        text: None,
        out: None,
        texts: None,
        out_dir: None,
        prefix: String::new(),
        seeds: vec![1],
        language: "auto".into(),
        batch: 16,
        max_frames: None,
        trim: false,
        float: false,
        quiet: false,
    };
    let mut i = 0;
    while i < a.len() {
        let k = a[i].as_str();
        match k {
            "--trim" | "--float" | "--quiet" => {
                *match k {
                    "--trim" => &mut o.trim,
                    "--float" => &mut o.float,
                    _ => &mut o.quiet,
                } = true;
                i += 1;
                continue;
            }
            "-h" | "--help" => return Err(USAGE.into()),
            _ => {}
        }
        let v = a.get(i + 1).ok_or_else(|| format!("{k}: missing value"))?.clone();
        let num = |v: &str| v.parse::<usize>().map_err(|e| format!("{k}: {e}"));
        match k {
            "--model" => o.model = v,
            "--ref" => o.ref_wav = v,
            "--ref-text" => o.ref_text = Some(v),
            "--text" => o.text = Some(v),
            "--out" => o.out = Some(v),
            "--texts" => o.texts = Some(v),
            "--out-dir" => o.out_dir = Some(v),
            "--prefix" => o.prefix = v,
            "--seeds" => o.seeds = v.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>().map_err(|e| format!("--seeds: {e}"))?,
            "--language" => o.language = v,
            "--batch" => o.batch = num(&v)?,
            "--max-frames" => o.max_frames = Some(num(&v)?),
            _ => return Err(format!("unknown option {k}\n{USAGE}").into()),
        }
        i += 2;
    }
    if o.model.is_empty() || o.ref_wav.is_empty() {
        return Err(format!("--model and --ref are required\n{USAGE}").into());
    }
    match (&o.text, &o.out, &o.texts, &o.out_dir) {
        (Some(_), Some(_), None, None) | (None, None, Some(_), Some(_)) => {}
        _ => return Err(format!("give either --text and --out, or --texts and --out-dir\n{USAGE}").into()),
    }
    if o.ref_text.as_deref().is_some_and(|t| t.trim().is_empty()) {
        return Err("--ref-text is empty (leave it out to clone from the speaker embedding alone)".into());
    }
    if o.seeds.is_empty() || o.seeds.len() > MAX_SEEDS {
        return Err(format!("--seeds: 1 to {MAX_SEEDS} seeds").into());
    }
    let mut s = o.seeds.clone();
    s.sort();
    if s.windows(2).any(|w| w[0] == w[1]) {
        return Err("--seeds: a seed is given twice".into());
    }
    if !(1..=1024).contains(&o.batch) {
        return Err("--batch: 1 to 1024".into());
    }
    if o.max_frames.is_some_and(|f| !(1..=MAX_FRAMES).contains(&f)) {
        return Err(format!("--max-frames: 1 to {MAX_FRAMES}").into());
    }
    Ok(o)
}

/// (id, text) pairs from {"id": "text", ...} or ["text", ...] (ids 0, 1, ...).
pub fn read_texts(path: &str) -> R<Vec<(String, String)>> {
    let j = json::parse_json(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)?;
    let v: Vec<(String, String)> = match j {
        Json::Obj(v) => v
            .into_iter()
            .map(|(k, v)| v.str().map(|s| (k.clone(), s.to_string())).ok_or_else(|| format!("{path}: {k} is not a string")))
            .collect::<Result<_, _>>()?,
        Json::Arr(v) => v
            .iter()
            .enumerate()
            .map(|(i, v)| v.str().map(|s| (i.to_string(), s.to_string())).ok_or_else(|| format!("{path}: item {i} is not a string")))
            .collect::<Result<_, _>>()?,
        _ => return Err(format!("{path}: expected {{\"id\": \"text\", ...}} or [\"text\", ...]").into()),
    };
    for (k, _) in &v {
        if k.is_empty() || k.contains(['/', '\\']) || k == "." || k == ".." || k.chars().any(char::is_control) {
            return Err(format!("{path}: {k:?} cannot be used in a file name").into());
        }
    }
    Ok(v)
}

/// The WAV file of one take.
fn out_path(a: &Args, id: &str, seed: u32) -> String {
    match (&a.out, &a.out_dir) {
        (Some(o), _) if a.seeds.len() == 1 => o.clone(),
        (Some(o), _) => match o.strip_suffix(".wav") {
            Some(stem) => format!("{stem}-s{seed}.wav"),
            None => format!("{o}-s{seed}.wav"),
        },
        (_, Some(d)) if a.seeds.len() == 1 => format!("{d}/{}{id}.wav", a.prefix),
        (_, Some(d)) => format!("{d}/{}{id}-s{seed}.wav", a.prefix),
        _ => unreachable!("parse() requires --out or --out-dir"),
    }
}

/// Every take gets its own file: refuses texts whose takes would write the same file twice (a key repeated in the
/// JSON object).
fn check_paths(a: &Args, texts: &[(String, String)]) -> R<()> {
    let mut seen = std::collections::HashSet::new();
    for (id, _) in texts {
        for &s in &a.seeds {
            let p = out_path(a, id, s);
            if !seen.insert(p.clone()) {
                return Err(format!("two takes would both be written to {p} (repeated text id {id:?}?)").into());
            }
        }
    }
    Ok(())
}

/// Frame limit (12.5 frames a second): about 1 s per 3 characters + 5 s, enough for slow Japanese reading
/// (7-8 morae a second), capped by the model's max_new_tokens.
pub fn frame_limit(chars: usize) -> usize {
    (((chars as f64 / 3.0 + 5.0) * 12.5).ceil() as usize).min(MAX_FRAMES)
}

pub fn main(a: &[String]) -> R<()> {
    let a = parse(a)?;
    let say = |m: String| {
        if !a.quiet {
            eprintln!("[kyukancho] {m}");
        }
    };
    let t0 = std::time::Instant::now();
    let texts = match (&a.text, &a.texts) {
        (Some(t), _) => vec![(String::new(), t.clone())],
        (_, Some(p)) => read_texts(p)?,
        _ => unreachable!(),
    };
    if texts.is_empty() {
        return Err("no texts".into());
    }
    if let Some((k, _)) = texts.iter().find(|(_, t)| t.trim().is_empty()) {
        return Err(format!("text {k:?} is empty").into());
    }
    for (k, t) in texts.iter().map(|(k, t)| (k.as_str(), t.as_str())).chain(a.ref_text.as_deref().map(|t| ("--ref-text", t))) {
        if crate::tok::has_combining(t) {
            say(format!("warning: {k:?} has combining marks (not NFC text); its tokens may differ from the reference"));
        }
    }
    check_paths(&a, &texts)?;
    if let Some(d) = &a.out_dir {
        std::fs::create_dir_all(d).map_err(|e| format!("{d}: {e}"))?;
    }
    let tk = Tok::load(&a.model)?;
    let ref_ids = match &a.ref_text {
        Some(t) => Some(tk.encode(&format!("<|im_start|>assistant\n{t}<|im_end|>\n"))?),
        None => None,
    };
    let ids: Vec<Vec<i32>> =
        texts.iter().map(|(_, t)| tk.encode(&format!("<|im_start|>assistant\n{t}<|im_end|>\n<|im_start|>assistant\n"))).collect::<R<_>>()?;
    let (y, sr) = audio::read_wav(&a.ref_wav)?;
    let wav = audio::resample(&y, sr, voice::SR)?;
    if wav.len() > voice::MAX_SECONDS * voice::SR {
        return Err(format!("{}: {:.1} s, at most {} s", a.ref_wav, wav.len() as f64 / voice::SR as f64, voice::MAX_SECONDS).into());
    }

    let max_chars = texts.iter().map(|(_, t)| t.chars().count()).max().unwrap();
    let maxf = a.max_frames.unwrap_or_else(|| frame_limit(max_chars));
    let max_ids = ids.iter().map(Vec::len).max().unwrap();
    let ref_frames = if ref_ids.is_some() { wav.len().div_ceil(1920) } else { 0 };
    let nref = ref_ids.as_ref().map_or(0, Vec::len);
    let tmax = 16 + ref_frames + nref + max_ids;
    let maxtrail = 8 + nref + max_ids;
    let jobs_n = texts.len() * a.seeds.len();
    let b = a.batch.min(jobs_n);
    let mut t = Talker::new(&a.model, b, tmax + maxf + 1, tmax, maxf, maxtrail)?;
    let lang = t.language(&a.language)?;
    let mf = st::File::open(&format!("{}/model.safetensors", a.model))?;
    let spk = voice::Ecapa::new(&mut t.g, &mf)?.embed(&mut t.g, &voice::mel(&wav))?;
    drop(mf);
    let ref_code: Vec<[i32; G]> = if ref_ids.is_some() {
        let sf = st::File::open(&format!("{}/speech_tokenizer/model.safetensors", a.model))?;
        voice::CodecEnc::new(&mut t.g, &sf)?.encode(&mut t.g, &wav)?
    } else {
        vec![]
    };
    let icl = ref_ids.as_deref().map(|r| (r, ref_code.as_slice()));
    let codec = Codec::new(&mut t.g, &format!("{}/speech_tokenizer", a.model))?;
    say(format!("loaded in {:.1}s: {} text(s) x {} seed(s), batch {b}, up to {maxf} frames", t0.elapsed().as_secs_f32(), texts.len(), a.seeds.len()));

    // longest texts first, so that each batch holds texts of similar length
    let mut jobs: Vec<(usize, u32)> = (0..texts.len()).flat_map(|i| a.seeds.iter().map(move |&s| (i, s))).collect();
    jobs.sort_by_key(|&(i, s)| (std::cmp::Reverse(ids[i].len()), i, s));
    let mut audio_s = 0.0;
    for chunk in jobs.chunks(b) {
        let mut prompts = vec![];
        let mut seeds = vec![];
        for k in 0..b {
            let (i, s) = chunk[k.min(chunk.len() - 1)]; // a short last batch repeats its last job in the spare slots
            prompts.push(t.prompt(&ids[i], icl, &spk, lang)?);
            seeds.push(s);
        }
        t.prefill(&prompts, &seeds)?;
        let lens = t.decode(true)?;
        let codes = t.codes(&lens)?;
        for (k, &(i, seed)) in chunk.iter().enumerate() {
            // as the reference: the reference codes are decoded in front (ICL mode) and cut off by their share
            let all: Vec<[i32; G]> = ref_code.iter().chain(&codes[k]).copied().collect();
            if codes[k].is_empty() {
                say(format!("{} s{seed}: no audio (the take ended at once)", texts[i].0));
                continue;
            }
            let w = codec.decode(&mut t.g, &all)?;
            let cut = (ref_code.len() as f64 / all.len() as f64 * w.len() as f64) as usize;
            let y = if a.trim { audio::trim(&w[cut..], voice::SR, 0.05) } else { w[cut..].to_vec() };
            audio_s += y.len() as f64 / voice::SR as f64;
            let path = out_path(&a, &texts[i].0, seed);
            audio::write_wav(&path, &y, voice::SR, a.float)?;
            let note = if lens[k] >= maxf { " (no end of speech: cut at the frame limit)" } else { "" };
            say(format!("{path} {:.1}s{note}", y.len() as f64 / voice::SR as f64));
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    say(format!("{} text(s) x {} seed(s) ready: {audio_s:.0}s of audio in {dt:.0}s", texts.len(), a.seeds.len()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> R<Args> {
        parse(&s.split_whitespace().map(String::from).collect::<Vec<_>>())
    }

    #[test]
    fn parses_one_text_and_many() {
        let a = args("--model m --ref r.wav --text hi --out o.wav").unwrap();
        assert_eq!((a.seeds.clone(), a.language.as_str(), a.batch, a.ref_text.is_none()), (vec![1], "auto", 16, true));
        let a = args("--model m --ref r.wav --ref-text t --texts t.json --out-dir d --seeds 7,11 --trim --language japanese").unwrap();
        assert_eq!((a.seeds, a.trim, a.language.as_str()), (vec![7, 11], true, "japanese"));
    }

    #[test]
    fn refuses_bad_arguments() {
        for bad in [
            "--ref r.wav --text hi --out o.wav",                             // no model
            "--model m --ref r.wav --text hi",                               // no output
            "--model m --ref r.wav --text hi --out o.wav --texts t.json",    // both kinds
            "--model m --ref r.wav --text hi --out o.wav --seeds 7,7",       // duplicate seed
            "--model m --ref r.wav --text hi --out o.wav --seeds x",         // not a number
            "--model m --ref r.wav --text hi --out o.wav --batch 0",         // empty batch
            "--model m --ref r.wav --text hi --out o.wav --max-frames 9000", // above max_new_tokens
            "--model m --ref r.wav --text hi --out o.wav --volume 3",        // unknown option
            "--model m --ref r.wav --text hi --out",                         // missing value
        ] {
            assert!(args(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn text_ids_must_be_file_names() {
        let dir = std::env::temp_dir().join(format!("kyukancho-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.json");
        let p = p.to_str().unwrap();
        std::fs::write(p, r#"["a", "b"]"#).unwrap();
        assert_eq!(read_texts(p).unwrap(), vec![("0".into(), "a".into()), ("1".into(), "b".into())]);
        for bad in [r#"{"../x": "a"}"#, r#"{"": "a"}"#, r#"{"a/b": "a"}"#, r#"{"a": 1}"#, r#""a""#] {
            std::fs::write(p, bad).unwrap();
            assert!(read_texts(p).is_err(), "{bad}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn two_takes_never_share_a_file() {
        let t = |ids: &[&str]| ids.iter().map(|i| (i.to_string(), "x".to_string())).collect::<Vec<_>>();
        let a = args("--model m --ref r.wav --texts t.json --out-dir d").unwrap();
        assert!(check_paths(&a, &t(&["line", "line"])).is_err()); // {"line": ..., "line": ...}
        assert!(check_paths(&a, &t(&["a", "b"])).is_ok());
        let a = args("--model m --ref r.wav --texts t.json --out-dir d --seeds 7,11").unwrap();
        assert!(check_paths(&a, &t(&["a-s7", "a"])).is_ok());
        let a = args("--model m --ref r.wav --texts t.json --out-dir d --prefix p").unwrap();
        assert!(check_paths(&a, &t(&["x", "x"])).is_err());
    }

    #[test]
    fn frame_limit_grows_with_the_text_and_is_capped() {
        assert_eq!(frame_limit(0), 63);
        assert!(frame_limit(300) > frame_limit(30));
        assert_eq!(frame_limit(1_000_000), MAX_FRAMES);
    }
}
