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
"""Reference for the voice prompt in strict float32 (the voice pipeline runs these in the model dtype, bf16):
writes TRACE/voice32.safetensors with
  wav (24 kHz input), mel [T, 128], spk_emb [2048] (ECAPA speaker encoder),
  enc [512, T25] (SEANet encoder), tf [512, T25] (encoder transformer), down [512, T12] (downsample), codes [T12, 16].
   uv run scripts/trace_voice.py --model SNAPSHOT --ref voice.wav --out TRACE
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import torch
from safetensors.torch import save_file
from qwen_tts import Qwen3TTSModel
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
tts = Qwen3TTSModel.from_pretrained(a.model, device_map="cuda:0", dtype=torch.float32)
m = tts.model
wav0, sr0 = tts._normalize_audio_inputs([a.ref])[0]
wav = librosa.resample(y=wav0.astype(np.float32), orig_sr=int(sr0), target_sr=24000)
mel = mel_spectrogram(torch.from_numpy(wav).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000, hop_size=256,
                      win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
with torch.no_grad():
    spk = m.speaker_encoder(mel.cuda())[0]
    enc = m.speech_tokenizer.model.encoder
    x = torch.from_numpy(wav).float().cuda()[None, None]
    e = enc.encoder(x)
    t = enc.encoder_transformer(e.transpose(1, 2)).last_hidden_state.transpose(1, 2)
    d = enc.downsample(t)
    codes = enc.quantizer.encode(d, 32)[:16, 0].T  # [T12, 16]
    n = -(-len(wav) // 1920)
    codes = codes[:n]
save_file({"wav": torch.from_numpy(wav.astype(np.float32)), "mel": mel[0].float().contiguous(), "spk_emb": spk.float().cpu().contiguous(),
           "enc": e[0].float().cpu().contiguous(), "tf": t[0].float().cpu().contiguous(), "down": d[0].float().cpu().contiguous(),
           "codes": codes.to(torch.int32).cpu().contiguous()}, str(Path(a.out) / "voice32.safetensors"))
print("wav", wav.shape, "mel", tuple(mel.shape), "enc", tuple(e.shape), "down", tuple(d.shape), "codes", tuple(codes.shape))
