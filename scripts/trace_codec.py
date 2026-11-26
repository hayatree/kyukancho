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
"""Reference for the 12 Hz codec decoder in float32 (the voice pipeline runs it in the model dtype, bf16): for every
trace case, decodes ref_code + codes and writes TRACE/<name>.codec.safetensors with
  quant [512, T] (RVQ decode), pre [T, 1024] (pre_conv + pre_transformer, first chunk), wav (chunked_decode, fp32).
   uv run scripts/trace_codec.py --model SNAPSHOT --trace TRACE_DIR
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--trace", required=True)
ap.add_argument("--no-tf32", action="store_true", help="strict fp32 convolutions (PyTorch lets cuDNN use TF32 by default)")
a = ap.parse_args()
if a.no_tf32:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
suffix = ".codec32" if a.no_tf32 else ".codec"
tr = Path(a.trace)
tok = Qwen3TTSTokenizer.from_pretrained(str(Path(a.model) / "speech_tokenizer"), device_map="cuda:0", dtype=torch.float32)
dec = tok.model.decoder
voice = load_file(str(tr / "voice.safetensors"))
for f in sorted(tr.glob("*.safetensors")):
    if f.name in ("voice.safetensors",) or ".codec" in f.name:
        continue
    t = load_file(str(f))
    codes = torch.cat([voice["ref_code"], t["codes"]], 0).long().cuda()  # [T, 16]
    with torch.no_grad():
        c = codes.T.unsqueeze(0)  # [1, 16, T]
        quant = dec.quantizer.decode(c[..., :300])
        pre = dec.pre_transformer(inputs_embeds=dec.pre_conv(quant).transpose(1, 2)).last_hidden_state
        wav = dec.chunked_decode(c).squeeze()
    save_file({"quant": quant[0].float().cpu().contiguous(), "pre": pre[0].float().cpu().contiguous(), "wav": wav.float().cpu().contiguous()},
              str(tr / f"{f.stem}{suffix}.safetensors"))
    print(f.stem, tuple(codes.shape), tuple(wav.shape), flush=True)
