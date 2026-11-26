<h1 align="center">kyukancho</h1>

<p align="center">Rust と CUDA で書いた <a href="https://github.com/QwenLM/Qwen3-TTS">Qwen3-TTS</a> の声の複製エンジン</p>

<p align="center"><a href="#クイックスタート"><b>クイックスタート</b></a> · <a href="#使い方">使い方</a> · <a href="#仕組み">仕組み</a> · <a href="#検証">検証</a> · <a href="#制限">制限</a></p>

<p align="center">
  <a href="https://github.com/hayatree/kyukancho/actions/workflows/ci.yml"><img src="https://github.com/hayatree/kyukancho/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="#ライセンス"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="License: MIT OR Apache-2.0"></a>
</p>

<p align="center"><sub><a href="README.md">English</a> · <b>日本語</b></sub></p>

声の見本の録音とテキストを渡すと、その声で読んだ 24 kHz の WAV を書き出します。モデルは
[Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) です。

- **テイクをまとめて生成**：複数のテキストと、それぞれの複数テイク（シードごとに1本）を1バッチでデコードします。候補をいくつか作って、良いものを選べます。
- **本家に忠実**：プロンプトとサンプリングの規則は `qwen_tts` と同じです。音声トークナイザーは fp32 の PyTorch との差が 2e-5 未満で、声の見本から作る符号も同じになります（「[検証](#検証)」を参照）。
- **全部が1つのバイナリ、依存は1つ**（[cudarc](https://github.com/coreylowman/cudarc)）：トークナイザー、話者エンコーダー、音声トークナイザーのエンコーダーとデコーダー、デコードのループまで入っています。実行時に Python は使いません。

現状は 0.1 です。声を複製する前に「[責任ある利用](#責任ある利用)」を読んでください。

## クイックスタート

Rust、CUDA ツールキット、NVIDIA GPU（詳しくは「[ビルド](#ビルド)」）と、モデルのダウンロード用に [uv](https://docs.astral.sh/uv/) があれば、次の手順で動きます。

    git clone https://github.com/hayatree/kyukancho && cd kyukancho
    cargo build --release --locked

    uvx --from huggingface_hub hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base \
        --local-dir models/Qwen3-TTS-12Hz-1.7B-Base

    ./target/release/kyukancho --model models/Qwen3-TTS-12Hz-1.7B-Base \
        --ref me.wav --ref-text "me.wav で話している内容。" --text "こんにちは、kyukancho です。" --out hello.wav

`me.wav` は複製したい声の数秒の録音（5〜15 秒くらいが向いています）、`--ref-text` はその正確な書き起こしです。

## ビルド

必要なもの：Linux、Ampere 世代以降の NVIDIA GPU（sm_80 以上、空きメモリ約6 GB）、cudarc 0.19 が対応する CUDA ツールキット（`nvcc` を使用し、cuBLAS は実行時に読み込み）、Rust 1.88 以上。

    cargo build --release --locked      # 実行ファイルは target/release/kyukancho

| 変数 | 既定値 | 内容 |
|---|---|---|
| `NVCC`, `CUDA_HOME` | `PATH` 上の `nvcc`、なければ `/usr/local/cuda` | カーネルをコンパイルする CUDA コンパイラ。cudarc は `CUDARC_CUDA_VERSION` がなければ `PATH` 上の `nvcc --version` を使います |
| `CUDA_ARCH` | `compute_80` | PTX のアーキテクチャ。実行する GPU 向けにドライバが JIT コンパイルします |
| `CUDA_SASS` | なし | 指定した GPU 向けの機械語も埋め込み、JIT を省きます（例：`86,89,121`）。コンテナで便利です |
| `CUDARC_CUDA_VERSION` | `nvcc --version` から判定 | バインディングの CUDA API の版（例：`12080`） |

NVIDIA DGX Spark（GB10、sm_121、CUDA 13.0、aarch64）で開発・動作確認しています。CI では x86-64 と CUDA 12.8 の環境（GPU なし）でビルドと CPU のテストを行っています。他の GPU での報告を歓迎します。

## 使い方

モデルのディレクトリには Hugging Face のスナップショット [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) を指定します（`config.json`、`model.safetensors`、`vocab.json`、`merges.txt`、`tokenizer_config.json`、`speech_tokenizer/model.safetensors` を読みます）。

    # 1テイク
    kyukancho --model ~/models/Qwen3-TTS-12Hz-1.7B-Base --ref me.wav --ref-text "me.wav で話している内容。" \
        --text "エンジンからこんにちは。" --out hello.wav

    # 複数のテキストを4テイクずつ：takes/cand-<id>-s<seed>.wav
    kyukancho --model ~/models/Qwen3-TTS-12Hz-1.7B-Base --ref me.wav --ref-text "..." \
        --texts texts.json --out-dir takes --prefix cand- --seeds 7,11,23,42 --trim

| 声の指定 | 効果 |
|---|---|
| `--ref R.wav --ref-text T` | 録音 R（書き起こしは T）の続きとして読みます（本家の ICL モード）。いちばん近い声になります |
| `--ref R.wav` だけ | R の話者埋め込みだけで声を決めます（`x_vector_only_mode`）。書き起こしは要りませんが、似方はゆるくなります |

録音：WAV（16/24/32 ビット PCM か 32 ビット浮動小数点）。チャンネル数は問いません（混ぜて1つにします）。1〜768 kHz、80 秒まで。

| オプション | 内容 |
|---|---|
| `--text TEXT --out FILE.wav` | テキスト1つ。シードが複数なら `FILE-s<seed>.wav` |
| `--texts FILE.json --out-dir DIR [--prefix STR]` | `{"id": "テキスト", ...}` か `["テキスト", ...]` → `DIR/<prefix><id>[-s<seed>].wav` |
| `--seeds LIST` | カンマ区切りのシード。1つにつき1テイク（既定は `1`、最大 256） |
| `--language L` | `auto`（既定、`qwen_tts` と同じ）か、モデルの言語：chinese, english, french, german, italian, japanese, korean, portuguese, russian, spanish |
| `--batch N` | まとめてデコードするテイク数（既定 16）。多いほど1テイクあたりは速く、GPU メモリは多く使います |
| `--max-frames N` | 1テイクあたり最大 N フレーム（1フレーム 0.08 秒。既定は、いちばん長いテキストの3文字につき1秒＋5秒、最大 8192） |
| `--trim` | 前後の無音（ピークの2%未満）を、50 ミリ秒を残して切ります |
| `--float` | 16 ビット PCM ではなく 32 ビット浮動小数点の WAV |
| `--quiet` | 標準エラーに進み具合を出しません |

サンプリングはモデルの `generation_config.json` のとおりです：どちらの段も top-k 50・温度 0.9、1つ目の符号だけ繰り返しの抑制 1.05。フレームの上限まで終わらなかったテイクも書き出し、そのことを表示します。

## 仕組み

| 段階 | ファイル | 内容 |
|---|---|---|
| テキスト | `tok.rs` | `vocab.json`、`merges.txt`、`tokenizer_config.json` から `transformers` が組み立てるとおりの Qwen2 のバイト単位 BPE |
| 声 | `audio.rs`, `voice.rs` | WAV → 24 kHz。メルスペクトログラム → ECAPA-TDNN の話者埋め込み。Mimi 型の音声トークナイザーのエンコーダー → 0.08 秒ごとに 16 個の符号。どれも fp32 |
| プロンプト | `talker.rs` | `generate_voice_clone` の talker への入力（テキストは streaming、ICL か x-vector だけ、言語か auto） |
| デコード | `talker.rs`, `kernels/kyukancho.cu` | 1フレームごとに、28 層の talker が1つ目の符号を、5 層の code predictor が残り 15 個を出します。全テイクで1フレームを1つの CUDA グラフにし、重みは bf16、計算は fp32 |
| 波形 | `codec.rs`, `kernels/codec.cu` | 12 Hz の音声トークナイザーのデコーダーを fp32 で、本家と同じ区切りで実行。つながりのために見本の符号を前に付けてデコードし、その分を切り落とします |
| 読み込み | `st.rs` | safetensors をメモリマップして GPU に流し込みます |

`narrate.rs` がコマンドライン、`dev.rs` が下の検証です。

1フレームの計算は、読む重みの量に比べて演算が少ないので、読むメモリを減らし、カーネルの起動を減らすように組んでいます。

- 1フレーム全体（code predictor の 15 ステップとそのサンプリング、次の入力、talker の1ステップ）を一度 CUDA グラフに記録し、1フレームにつき1回の起動で再生します。
- attention は KV キャッシュの埋まっている部分だけを読みます。
- 小さな行列積では、各重みをテイクごとではなく、バッチ全体で1回だけ読みます。

## 検証

各段階を Python の実装（`qwen_tts` 0.1.1、PyTorch 2.10、`transformers` 4.57.3）と比べました。おもに日本語のテキストと 13 秒の日本語の録音を使っています。

| 段階 | 比べた相手 | 結果 |
|---|---|---|
| トークナイザー | `transformers`。日本語 1036 文と、いろいろな文字の 56 文（アクセント付きのラテン文字、キリル文字、CJK、韓国語、アラビア語、絵文字、数字、空白、特殊トークン） | 2 文以外は同じ。違ったのは分解されたアクセント（`transformers` は先に NFC にする）とタイ語の母音記号 |
| プロンプト | `qwen_tts`。ICL と x-vector だけ、日本語・英語・auto | 長さは同じ。値の差は bf16 の丸めの範囲 |
| 話者埋め込み（ECAPA） | PyTorch（厳密な fp32） | 最大差 3e-6（cosine 1.0）。メルスペクトログラムは 1.4e-4 以内 |
| 音声トークナイザーのエンコーダー | PyTorch（厳密な fp32） | 16 段すべて、全フレーム（167）で同じ符号。48 kHz から kyukancho 自身のリサンプラーを通しても、各段 167 中 162〜167 |
| 音声トークナイザーのデコーダー | PyTorch（厳密な fp32） | 最大差 1.5e-5（PyTorch 既定の TF32 のほうがずっと離れています） |
| デコード（本家の符号を文脈に与える） | PyTorch の bf16 の記録 | 1つ目の符号の1位は 98〜100% のフレームで、残りの符号の1位は約 95% で一致。違った所のロジットの差は 0.25 以内（bf16 の1〜2目盛り） |
| サンプリング | サンプリングありの `qwen_tts`（同じ符号を文脈に与える） | logits の処理は同じ（`generate()` が組み立てたものを記録して確認）。分布の差は全変動距離で 1.0%（1つ目の符号）と 3.2%（残りの符号）。kyukancho をバッチ1とバッチ16で動かしたときの差と同じ大きさです。GPU のサンプラーで 65536 回引いた頻度も、50 位の同点を含めて、本家の scores と標本の揺れの範囲で一致します |

bf16 の丸めの違いは、どの2つの実装のあいだでもあり、greedy でも数フレームで分かれます。そこで出力も比べました。日本語 32 文を、それぞれの実装で 6 シードずつ（192 テイクずつ）同じ録音の声で読ませ、カタカナで書き起こす Whisper のモデルで聞き取って、期待する読みと比べています。

| | `qwen_tts` | kyukancho |
|---|---|---|
| 読みの文字誤り率 | 0.016 | 0.017 |
| 読み違えた語（2つの書き起こしが一致したもの） | 33 | 35 |
| 音が途切れたテイク | 6 | 2 |
| 問題が見つからなかったテイク | 149 | 154 |

`qwen_tts` だけでも、3 シードの組を替えると読み違いは 13 語から 20 語に変わったので、この差はシードによるばらつきの範囲です。

入力・オプション・GPU・ビルドが同じなら、同じシードの並びからは毎回ビット単位で同じ音声ができます。シードで PyTorch のテイクは再現しません（乱数はこのエンジン独自のもの）。また、バッチの大きさが違うと、同じシードでも少し違う結果になることがあります。

検証をやり直すには、スクリプトを [uv](https://docs.astral.sh/uv/) で実行します（上で使った版を、各スクリプトに固定してあります）。スクリプトが書き出した基準と、エンジンが自分の結果を比べます。

    uv run scripts/trace_tokens.py --model DIR --texts texts.json --out tokens.json     # {"名前": "テキスト", ...}
    kyukancho dev tok DIR texts.json tokens.json

    uv run scripts/trace.py --model DIR --ref voice.wav --ref-text "..." --texts texts.json --out trace
    kyukancho dev talker DIR trace                     # プロンプト、文脈を与えたときと greedy の符号
    kyukancho dev say DIR trace out 7,11               # 記録の全テキストをサンプリングで読む

    uv run scripts/trace_voice.py --model DIR --ref voice.wav --out trace
    kyukancho dev voice DIR trace voice.wav            # メル、話者埋め込み、エンコーダーの符号

    uv run scripts/trace_codec.py --model DIR --trace trace --no-tf32
    CODEC_REF=codec32 kyukancho dev codec DIR trace    # 音声トークナイザーのデコーダー

    uv run scripts/trace_sample.py --model DIR --ref voice.wav --ref-text "..." --texts texts.json --ids a,b --out dist
    kyukancho dev dist DIR dist/dist-a.safetensors dist/dist-b.safetensors
    kyukancho dev sampler dist/dist-a.safetensors      # GPU のサンプラーの頻度と本家の scores

## 制限

- 対応するのは Qwen3-TTS-12Hz-1.7B-Base（声の複製）だけです。CustomVoice・VoiceDesign のチェックポイント、0.6B のモデル、25 Hz のトークナイザーは受け付けません。ストリーミング出力、ファインチューニング、悪いテイクの自動やり直しはありません。シードを複数作って選んでください。
- テキストは渡されたままトークン化します。`transformers` のような NFC の正規化はしません（分解されたアクセントなど、結合文字を含むテキストには警告を出します）。
- 入力は WAV だけです（`ffmpeg -i in.mp3 out.wav`）。録音は 80 秒まで。
- ライブラリではなくコマンドラインのツールです。GPU のバッファはプロセスの終了時に解放されます。
- Linux と NVIDIA GPU だけです。

## 責任ある利用

複製してよいのは、自分の声か、持ち主が同意した声を、同意した用途に使う場合だけです。合成音声で人になりすましたり、聞き手をだましたり、声による認証をすり抜けたりしないでください。本物の録音と取り違えられるおそれがある所では、合成音声だと明示してください。肖像・同意・表示に関する法律は国によって違います。このエンジンは透かしを入れません。

## セキュリティ

このエンジンはネットワークにアクセスしません。モデルのディレクトリ、録音、テキストを読み、WAV を書くだけです。モデルのファイル・WAV・JSON は検証つきの読み込みを通ります（オフセット、テンソルの形、トークン ID、設定値、入れ子の深さを確かめます）。モデルは safetensors と JSON からしか読まないので、チェックポイントのコードが実行されることはありません。ただし悪意のあるチェックポイントでも出力をおかしくすることはできるので、信頼できる所から入手したモデルを使ってください。

## ライセンス

[Apache License 2.0](LICENSE-APACHE) か [MIT](LICENSE-MIT) のどちらかを選べます。モデルの重みは含みません（Qwen3-TTS：Apache-2.0、Alibaba Cloud の Qwen チーム）。

kyukancho は [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)（Apache-2.0）の独立した実装で、`qwen_tts` を1段ずつたどって書いています。ほかに Hugging Face の `transformers`（トークナイザーの動作、Mimi のエンコーダー、logits の処理）と cudarc を土台にしており、WAV・safetensors・GPU まわりのコードは [oumu](https://github.com/hayatree/oumu) と共通です。Qwen3-TTS と `transformers` に由来する部分は [NOTICE](NOTICE) にまとめています。
