# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "qwen-tts==0.1.1",
#     "transformers==4.57.3",
#     "accelerate==1.12.0",
#     "torch==2.10.0",
#     "torchaudio==2.10.0",
#     "librosa==0.11.0",
#     "numpy==2.5.5",
#     "safetensors==0.8.0",
# ]
# ///
"""Reference traces from the PyTorch implementation (qwen_tts), to check the Rust engine step by step.

For the voice prompt (ref wav + transcript) and each text, writes OUT/<name>.safetensors with
  voice:  ref_wav_in / ref_sr_in (as read), ref_wav (librosa soxr_hq to 24 kHz), ref_mel [T,128], spk_emb [2048], ref_code [T,16]
  text:   ids (assistant text tokens), ref_ids, inputs_embeds [L,2048], trailing [N,2048],
          codes [F,16] (greedy: do_sample=False for talker and predictor), wav (decode of ref_code + codes, ref part cut)
and OUT/tokens.json with the token ids of every text (tokenizer check).
   uv run scripts/trace.py --model SNAPSHOT --ref voice.wav --ref-text "..." --texts texts.json --out DIR \
       [--language Japanese] [--x-vector-only]
then `kyukancho dev talker SNAPSHOT DIR [language [xvec]]`.
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from qwen_tts import Qwen3TTSModel
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--ref-text", required=True)
ap.add_argument("--texts", required=True, help="JSON {name: text}")
ap.add_argument("--out", required=True)
ap.add_argument("--max-frames", type=int, default=600)
ap.add_argument("--language", default="Japanese")
ap.add_argument("--x-vector-only", action="store_true", help="clone from the speaker embedding alone (no ICL)")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

tts = Qwen3TTSModel.from_pretrained(a.model, device_map="cuda:0", dtype=torch.bfloat16)
m = tts.model
texts = json.loads(Path(a.texts).read_text())

# voice prompt
prompt = tts.create_voice_clone_prompt(ref_audio=a.ref, ref_text=a.ref_text, x_vector_only_mode=a.x_vector_only)[0]
import librosa
wav0, sr0 = tts._normalize_audio_inputs([a.ref])[0]
wav = librosa.resample(y=wav0.astype(np.float32), orig_sr=int(sr0), target_sr=24000)  # as both encoders do
mel = mel_spectrogram(torch.from_numpy(wav).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000, hop_size=256,
                      win_size=1024, fmin=0, fmax=12000).transpose(1, 2)[0]
save_file({"ref_wav_in": torch.from_numpy(wav0.astype(np.float32)), "ref_sr_in": torch.tensor([sr0], dtype=torch.int32),
           "ref_wav": torch.from_numpy(wav.astype(np.float32)), "ref_mel": mel.float().contiguous(),
           "spk_emb": prompt.ref_spk_embedding.float().cpu().contiguous(), "ref_code": (prompt.ref_code if prompt.ref_code is not None else
                       tts.create_voice_clone_prompt(ref_audio=a.ref, ref_text=a.ref_text)[0].ref_code).to(torch.int32).cpu().contiguous()},
          str(out / "voice.safetensors"))
print("voice", wav.shape, tuple(mel.shape), flush=True)

# capture the talker inputs
seen = {}
orig = m.talker.generate
def spy(**kw):
    seen["inputs_embeds"] = kw["inputs_embeds"][0].float().cpu()
    seen["trailing"] = kw["trailing_text_hidden"][0].float().cpu()
    return orig(**kw)
m.talker.generate = spy
orig_gen = m.generate
def spy_gen(**kw):
    r = orig_gen(**kw)
    seen["codes"] = r[0]
    return r
m.generate = spy_gen

tokens = {"ref": tts._tokenize_texts([tts._build_ref_text(a.ref_text)])[0][0].tolist()}
for name, text in texts.items():
    ids = tts._tokenize_texts([tts._build_assistant_text(text)])[0][0]
    tokens[name] = ids.tolist()
    wavs, sr = tts.generate_voice_clone(text=text, language=a.language, voice_clone_prompt=[prompt], do_sample=False,
                                        subtalker_dosample=False, max_new_tokens=a.max_frames)
    codes = seen["codes"]
    save_file({"ids": ids.to(torch.int32).cpu(), "inputs_embeds": seen["inputs_embeds"].contiguous(),
               "trailing": seen["trailing"].contiguous(), "codes": codes[0].to(torch.int32).cpu().contiguous(),
               "wav": torch.from_numpy(np.asarray(wavs[0], dtype=np.float32))}, str(out / f"{name}.safetensors"))
    print(name, len(ids), tuple(codes[0].shape), f"{len(wavs[0]) / sr:.2f}s", flush=True)
(out / "tokens.json").write_text(json.dumps({"texts": {**texts, "ref": a.ref_text}, "ids": tokens}, ensure_ascii=False))
