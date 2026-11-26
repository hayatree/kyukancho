<h1 align="center">kyukancho</h1>

<p align="center"><a href="https://github.com/QwenLM/Qwen3-TTS">Qwen3-TTS</a> voice cloning in Rust and CUDA.</p>

<p align="center"><a href="#quick-start"><b>Quick start</b></a> · <a href="#usage">Usage</a> · <a href="#how-it-works">How it works</a> · <a href="#verification">Verification</a> · <a href="#limitations">Limitations</a></p>

<p align="center">
  <a href="https://github.com/hayatree/kyukancho/actions/workflows/ci.yml"><img src="https://github.com/hayatree/kyukancho/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="#license"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="License: MIT OR Apache-2.0"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="README.ja.md">日本語</a></sub></p>

Give it a recording of a voice and some text; it writes 24 kHz WAV files in that voice, using
[Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base).

- **Batched takes**: several texts and several takes of each (one per seed) are decoded together, so you can
  generate candidates and keep the best.
- **Faithful to the reference**: the same prompt as `qwen_tts`, the same sampling rules, the speech tokenizer within
  2e-5 of PyTorch in fp32, and the same codes for the voice recording (see [Verification](#verification)).
- **All of it in one binary, one dependency** ([cudarc](https://github.com/coreylowman/cudarc)): tokenizer, speaker
  encoder, speech tokenizer encoder and decoder, and the decoding loop. No Python at run time.

Status: 0.1. Read [Responsible use](#responsible-use) before cloning a voice.

## Quick start

You need Rust, a CUDA toolkit and an NVIDIA GPU (see [Build](#build)), plus [uv](https://docs.astral.sh/uv/) to download the model:

    git clone https://github.com/hayatree/kyukancho && cd kyukancho
    cargo build --release --locked

    uvx --from huggingface_hub hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base \
        --local-dir models/Qwen3-TTS-12Hz-1.7B-Base

    ./target/release/kyukancho --model models/Qwen3-TTS-12Hz-1.7B-Base \
        --ref me.wav --ref-text "What I say in me.wav." --text "Hello from kyukancho." --out hello.wav

`me.wav` is a few seconds of the voice to clone (5 to 15 s works well) and `--ref-text` its exact transcript.

## Build

Requirements: Linux, an NVIDIA GPU of the Ampere generation or newer (sm_80+) with about 6 GB free, a CUDA toolkit
supported by cudarc 0.19 (`nvcc`; cuBLAS is loaded at run time), and Rust 1.88+.

    cargo build --release --locked      # the binary is target/release/kyukancho

| variable | default | |
|---|---|---|
| `NVCC`, `CUDA_HOME` | `nvcc` on `PATH`, then `/usr/local/cuda` | CUDA compiler for the kernels; cudarc still runs `nvcc --version` from `PATH` unless `CUDARC_CUDA_VERSION` is set |
| `CUDA_ARCH` | `compute_80` | PTX architecture; the driver JIT-compiles it for the GPU |
| `CUDA_SASS` | none | also embed machine code for these GPUs, e.g. `86,89,121`, to skip the JIT (useful in containers) |
| `CUDARC_CUDA_VERSION` | from `nvcc --version` | CUDA API version of the bindings, e.g. `12080` |

Developed and tested on an NVIDIA DGX Spark (GB10, sm_121, CUDA 13.0, aarch64). CI builds and runs the CPU tests on
x86-64 with CUDA 12.8, without a GPU. Reports from other GPUs are welcome.

## Usage

The model directory is the Hugging Face snapshot
[Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (`config.json`,
`model.safetensors`, `vocab.json`, `merges.txt`, `tokenizer_config.json` and `speech_tokenizer/model.safetensors`
are read).

    # one take
    kyukancho --model ~/models/Qwen3-TTS-12Hz-1.7B-Base --ref me.wav --ref-text "What I say in me.wav." \
        --text "Hello from the engine." --out hello.wav

    # several texts, four takes each: takes/cand-<id>-s<seed>.wav
    kyukancho --model ~/models/Qwen3-TTS-12Hz-1.7B-Base --ref me.wav --ref-text "..." \
        --texts texts.json --out-dir takes --prefix cand- --seeds 7,11,23,42 --trim

| voice options | effect |
|---|---|
| `--ref R.wav --ref-text T` | continues the recording R, whose exact transcript is T (the reference's ICL mode): the closest clone |
| `--ref R.wav` alone | the voice comes from the speaker embedding of R only (`x_vector_only_mode`): no transcript needed, a looser clone |

Recordings: WAV, 16/24/32-bit PCM or 32-bit float, any number of channels (mixed down), 1–768 kHz, at most 80 s.

| option | |
|---|---|
| `--text TEXT --out FILE.wav` | one text; with several seeds the files are `FILE-s<seed>.wav` |
| `--texts FILE.json --out-dir DIR [--prefix STR]` | `{"id": "text", ...}` or `["text", ...]` → `DIR/<prefix><id>[-s<seed>].wav` |
| `--seeds LIST` | comma-separated seeds, one take each (default `1`, at most 256) |
| `--language L` | `auto` (default, as in `qwen_tts`) or one of the model's languages: chinese, english, french, german, italian, japanese, korean, portuguese, russian, spanish |
| `--batch N` | takes decoded together (default 16); more is faster per take and needs more GPU memory |
| `--max-frames N` | at most N frames of 0.08 s per take (default: 1 s per 3 characters of the longest text + 5 s, at most 8192) |
| `--trim` | cut leading and trailing silence (below 2% of the peak), keeping 50 ms |
| `--float` | 32-bit float WAV instead of 16-bit PCM |
| `--quiet` | no progress on standard error |

Sampling is the model's `generation_config.json`: top-k 50 and temperature 0.9 for both stages, repetition penalty
1.05 for the first codebook. A take that reaches the frame limit without ending is written anyway and reported.

## How it works

| step | files | |
|---|---|---|
| text | `tok.rs` | Qwen2's byte-level BPE as `transformers` loads it from `vocab.json`, `merges.txt` and `tokenizer_config.json` |
| voice | `audio.rs`, `voice.rs` | WAV → 24 kHz; mel spectrogram → ECAPA-TDNN speaker embedding; Mimi-style speech tokenizer encoder → 16 codes per 0.08 s, all in fp32 |
| prompt | `talker.rs` | the talker input of `generate_voice_clone` (streaming text, ICL or x-vector only, language or auto) |
| decoding | `talker.rs`, `kernels/kyukancho.cu` | per frame: the 28-layer talker gives the first code, the 5-layer code predictor the other 15; one CUDA graph per frame for all takes; bf16 weights, fp32 arithmetic |
| waveform | `codec.rs`, `kernels/codec.cu` | the 12 Hz speech tokenizer decoder in fp32, in chunks as the reference decodes; the reference codes are decoded in front for continuity and cut off |
| loading | `st.rs` | safetensors memory-mapped and streamed to the GPU |

`narrate.rs` is the command line and `dev.rs` holds the checks below.

A frame does little arithmetic for each weight it reads, so the loop is built around reading less memory and
launching fewer kernels:

- A whole frame (15 code predictor steps, their sampling, the next input and the talker step) is captured once as a
  CUDA graph and replayed with one launch per frame.
- Attention reads only the filled part of the KV cache.
- Small matrix products read each weight once for all takes in the batch, not once per take.

## Verification

Each stage was compared with the Python implementation (`qwen_tts` 0.1.1, PyTorch 2.10, `transformers` 4.57.3),
mostly with Japanese texts and a 13 s Japanese recording:

| stage | compared with | result |
|---|---|---|
| tokenizer | `transformers`, 1036 Japanese texts and 56 texts in many scripts (Latin with accents, Cyrillic, CJK, Korean, Arabic, emoji, digits, whitespace, special tokens) | all identical except two: decomposed accents (`transformers` applies NFC first) and Thai vowel signs |
| prompt | `qwen_tts`, ICL and x-vector only, Japanese, English and auto | same length; values within bf16 rounding |
| speaker embedding (ECAPA) | PyTorch, strict fp32 | max difference 3e-6 (cosine 1.0); mel spectrogram within 1.4e-4 |
| speech tokenizer encoder | PyTorch, strict fp32 | all 16 codebooks identical on every frame (167 frames); through kyukancho's own resampler from 48 kHz, 162–167 of 167 per codebook |
| speech tokenizer decoder | PyTorch, strict fp32 | max difference 1.5e-5 (PyTorch's own TF32 default is much further away) |
| decoding, the reference codes fed back | PyTorch bf16 trace | the top first code agrees on 98–100% of frames and the top other codes on about 95%; where they differ, the logits are within 0.25 (one or two bf16 steps) |
| sampling | `qwen_tts` with sampling, the same codes fed back | the logits processors are the same (checked by recording the ones `generate()` builds); the distributions differ by 1.0% (first code) and 3.2% (other codes) in total variation, the same as kyukancho run with a batch of 1 against itself with a batch of 16; the GPU sampler's frequencies over 65536 draws match the reference's scores within sampling noise, ties at the 50th score included |

bf16 rounding differences between any two implementations make greedy decoding part ways after a few frames, so the
output was also compared: 32 Japanese sentences, each read with 6 seeds by each implementation (192 takes each), the
same recording, scored by transcribing each take with a Whisper model that writes katakana and comparing that with
the expected reading:

| | `qwen_tts` | kyukancho |
|---|---|---|
| character error rate of the reading | 0.016 | 0.017 |
| misread words (two transcriptions agree) | 33 | 35 |
| takes with audible dropouts | 6 | 2 |
| takes with no problem found | 149 | 154 |

Between two sets of 3 seeds, `qwen_tts` alone went from 13 to 20 misread words, so these differences are within the
spread of the seeds.

With the same inputs, options, GPU and build, the same seed list gives bit-identical audio on every run. Seeds do
not reproduce PyTorch takes (the random numbers are the engine's own), and a seed can come out slightly different in
a batch of a different size.

To repeat the checks, run the scripts with [uv](https://docs.astral.sh/uv/), which installs the versions used above
(pinned in each script). Each script writes a reference that the engine compares itself with:

    uv run scripts/trace_tokens.py --model DIR --texts texts.json --out tokens.json     # {"name": "text", ...}
    kyukancho dev tok DIR texts.json tokens.json

    uv run scripts/trace.py --model DIR --ref voice.wav --ref-text "..." --texts texts.json --out trace
    kyukancho dev talker DIR trace                     # prompt, teacher-forced and greedy codes
    kyukancho dev say DIR trace out 7,11               # sample every text of the trace

    uv run scripts/trace_voice.py --model DIR --ref voice.wav --out trace
    kyukancho dev voice DIR trace voice.wav            # mel, speaker embedding, encoder codes

    uv run scripts/trace_codec.py --model DIR --trace trace --no-tf32
    CODEC_REF=codec32 kyukancho dev codec DIR trace    # speech tokenizer decoder

    uv run scripts/trace_sample.py --model DIR --ref voice.wav --ref-text "..." --texts texts.json --ids a,b --out dist
    kyukancho dev dist DIR dist/dist-a.safetensors dist/dist-b.safetensors
    kyukancho dev sampler dist/dist-a.safetensors      # the GPU sampler's frequencies vs the reference's scores

## Limitations

- Qwen3-TTS-12Hz-1.7B-Base only (voice cloning); the CustomVoice and VoiceDesign checkpoints, the 0.6B model and the
  25 Hz tokenizer are refused. No streaming output, fine-tuning, or automatic retry of bad takes: generate several
  seeds and pick.
- Text is tokenised as given: it is not NFC-normalised as `transformers` does (a warning is printed for text with
  combining marks, such as decomposed accents).
- WAV input only (`ffmpeg -i in.mp3 out.wav`); recordings up to 80 s.
- A command-line tool, not a library: GPU buffers are freed when the process exits.
- Linux and NVIDIA GPUs only.

## Responsible use

Clone only your own voice or a voice whose owner agreed to it, for the use they agreed to. Do not use synthetic
speech to impersonate people, deceive listeners or get around voice-based security, and say that speech is synthetic
where it could be taken for a real recording. Laws on likeness, consent and disclosure differ between countries. The
engine adds no watermark.

## Security

The engine makes no network access: it reads the model directory, the recording and the texts, and writes WAV files.
Model files, WAV and JSON go through validating readers (offsets, tensor shapes, token ids, configuration values and
nesting depth are checked), and the model is read only from safetensors and JSON, so no code from the checkpoint is
run. A hostile checkpoint can still make the output wrong: use models from sources you trust.

## License

[Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. Model weights are not included
(Qwen3-TTS: Apache-2.0, by the Qwen team, Alibaba Cloud).

kyukancho is an independent implementation of [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache-2.0) and
follows `qwen_tts` step by step. It also builds on Hugging Face `transformers` (tokenizer behaviour, the Mimi encoder,
the logits processors) and cudarc, and shares its WAV, safetensors and GPU code with
[oumu](https://github.com/hayatree/oumu); [NOTICE](NOTICE) lists the parts derived from Qwen3-TTS and `transformers`.
