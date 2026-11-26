# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "transformers==4.57.3",
# ]
# ///
"""Reference token ids for `kyukancho dev tok`: the model's tokenizer as transformers loads it (Qwen2TokenizerFast).
   uv run scripts/trace_tokens.py --model SNAPSHOT --texts texts.json --out tokens.json
texts.json is {"name": "text", ...}; tokens.json is {"name": [ids], ...} (no special tokens added).
"""
import argparse, json
from pathlib import Path

from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
for k in ("--model", "--texts", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
texts = json.loads(Path(a.texts).read_text())
Path(a.out).write_text(json.dumps({k: tok.encode(v, add_special_tokens=False) for k, v in texts.items()}))
print(type(tok).__name__, len(texts), "texts")
