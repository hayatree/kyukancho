# Changelog

## 0.1.0 (unreleased)

- First version: Qwen3-TTS-12Hz-1.7B-Base voice cloning from text to 24 kHz WAV in one binary (tokenizer, speaker
  encoder, speech tokenizer encoder and decoder, decoding loop), with ICL and x-vector-only voice prompts, all of the
  model's languages and auto, several texts and seeds decoded as one batch, and checks against the reference
  implementation (`scripts/`, `kyukancho dev`).
