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
"""Reference for the sampling distributions: runs the real (sampling) generate_voice_clone and records, for every frame,
the raw logits and the processed scores of the talker and of the code predictor, the sampled codes, and the logits
processors generate() actually built. kyukancho's `dev dist` feeds the same codes and compares its distributions.
   uv run scripts/trace_sample.py --model SNAPSHOT --ref voice.wav --ref-text "..." --texts T.json --ids a,b --seed 7 --out DIR
writes DIR/dist-<id>.safetensors and DIR/dist-<id>.json (texts, processors).
"""
import argparse, json, random
from pathlib import Path

import numpy as np
import torch
import transformers.generation.utils as gu
from safetensors.torch import save_file
from qwen_tts import Qwen3TTSModel

ap = argparse.ArgumentParser()
for k in ("--model", "--ref", "--ref-text", "--texts", "--ids", "--out"):
    ap.add_argument(k, required=True)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
tts = Qwen3TTSModel.from_pretrained(a.model, device_map="cuda:0", dtype=torch.bfloat16)
m = tts.model
prompt = tts.create_voice_clone_prompt(ref_audio=a.ref, ref_text=a.ref_text)
texts = json.loads(Path(a.texts).read_text())

procs = []
orig_glp = gu.GenerationMixin._get_logits_processor


def glp(self, *x, **k):
    r = orig_glp(self, *x, **k)
    procs.append([type(self).__name__] + [f"{type(p).__name__} {({k: (v.tolist() if hasattr(v, 'tolist') and getattr(v, 'numel', lambda: 0)() < 8 else str(type(v))) if hasattr(v, 'shape') else v for k, v in vars(p).items()})}" for p in r])
    return r


gu.GenerationMixin._get_logits_processor = glp
cap = {}
orig_t, orig_p = m.talker.generate, m.talker.code_predictor.generate


def tgen(*x, **k):
    k.update(output_logits=True, output_scores=True)
    r = orig_t(*x, **k)
    cap["t"] = r
    return r


def pgen(*x, **k):
    k.update(output_logits=True, output_scores=True)
    r = orig_p(*x, **k)
    cap["p"].append(r)
    return r


m.talker.generate, m.talker.code_predictor.generate = tgen, pgen
item = prompt[0]
for kid in a.ids.split(","):
    x = texts[kid]
    text = x["yomi"] if isinstance(x, dict) else x
    procs.clear()
    cap.clear()
    cap["p"] = []
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    with torch.no_grad():
        tts.generate_voice_clone(text=text, language="Japanese", voice_clone_prompt=prompt)
    t, ps = cap["t"], cap["p"]
    first = t.sequences[0].int().cpu()  # [F (+ eos)]
    n = len(ps)
    rest = torch.stack([p.sequences[0, -15:] for p in ps]).int().cpu()  # [n, 15]
    out = {
        "first": first.contiguous(),
        "rest": rest.contiguous(),
        "t_logits": torch.stack([l[0] for l in t.logits]).float().cpu().contiguous(),  # [F, 3072]
        "t_scores": torch.stack([s[0] for s in t.scores]).float().cpu().contiguous(),
        "p_logits": torch.stack([torch.stack([l[0] for l in p.logits]) for p in ps]).float().cpu().contiguous(),  # [n, 15, 2048]
        "p_scores": torch.stack([torch.stack([s[0] for s in p.scores]) for p in ps]).float().cpu().contiguous(),
        "ref_code": item.ref_code.int().cpu().contiguous(),
        "spk_emb": item.ref_spk_embedding.float().cpu().contiguous(),
    }
    save_file(out, str(Path(a.out) / f"dist-{kid}.safetensors"))
    Path(a.out, f"dist-{kid}.json").write_text(json.dumps({"text": text, "ref_text": a.ref_text, "seed": a.seed, "processors": procs[:2]}, ensure_ascii=False, indent=1))
    print(kid, "frames", n, "first", tuple(first.shape), "processors:", [p[:3] for p in procs[:2]], flush=True)
