# Llama-3.2-3B-Instruct LoRA Fine-tuning on Apple Silicon

Llama-3.2-3B-Instruct を日本語Alpacaデータセットで LoRA fine-tuning するプロジェクト。

ベースにした記事: <https://note.com/izai/n/n215ef44f6594>
変更点: **Apple Silicon (MPS) 向けに bitsandbytes / 4bit量子化を使わず、bf16 LoRA で学習する構成**に差し替え。

---

## 動作環境

- macOS (Apple Silicon / arm64) — 動作確認は macOS 15.7.5 + MacBook Pro M2 Max / 64GB
- Homebrew
- Hugging Face アカウント + Meta Llama の利用許諾承認

---

## セットアップ

### 1. pyenv で Python 3.11.9 を入れる

```bash
brew install pyenv
```

`~/.zshrc` の末尾に以下を追記（`pyenv` コマンドを常用するため）:

```bash
export PYENV_ROOT="$HOME/.pyenv"
command -v pyenv >/dev/null || export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
```

反映:

```bash
source ~/.zshrc
pyenv install 3.11.9
```

### 2. このディレクトリに入って仮想環境を作る

```bash
cd /path/to/llama-fc
pyenv local 3.11.9            # .python-version を作る
python -m venv Llama_FT_env
source Llama_FT_env/bin/activate
python -m pip install --upgrade pip
```

### 3. 依存ライブラリを入れる

```bash
pip install -r requirements.txt
```

`requirements.txt` は Apple Silicon 向けに調整済（`bitsandbytes` を外し、`torch` を CUDA指定なしにしてある）。

```
torch==2.5.1
transformers==4.47.1
datasets==3.2.0
peft==0.14.0
accelerate==1.2.1
wandb==0.19.8
sentencepiece
protobuf
```

### 4. Hugging Face トークンを保存する

[Hugging Face Tokens](https://huggingface.co/settings/tokens) で Read 権限（または Fine-grained + "Read access to contents of all public gated repos you can access"）のトークンを発行してから:

```bash
mkdir -p ~/.cache/huggingface
printf '%s' 'hf_ここにあなたのトークン' > ~/.cache/huggingface/token
chmod 600 ~/.cache/huggingface/token
```

### 5. Llama-3.2-3B-Instruct の利用許諾を申請する

<https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct> でアクセス申請。承認されるまで数分〜数時間待つ（バナーが "You have been granted access to this model" になればOK）。

承認状態の確認:

```bash
python -c "from huggingface_hub import model_info; m=model_info('meta-llama/Llama-3.2-3B-Instruct'); print('gated:', getattr(m,'gated',None))"
```

---

## データセットとモデルの取得

### データセット（日本語Alpaca）

```bash
mkdir -p data
curl -sL -o data/alpaca_cleaned_ja.json \
  https://raw.githubusercontent.com/shi3z/alpaca_ja/main/alpaca_cleaned_ja.json
```

- 出典: <https://github.com/shi3z/alpaca_ja>
- 51,716レコード / カラム: `instruction`, `input`, `output`
- **商用利用不可**

### モデル（HF キャッシュに置かれる）

LoRA学習スクリプトの初回実行時に自動でダウンロードされる。手動で先行ダウンロードしたい場合:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "meta-llama/Llama-3.2-3B-Instruct",
    allow_patterns=[
        "config.json","generation_config.json",
        "model*.safetensors*","model.safetensors.index.json",
        "special_tokens_map.json","tokenizer.json","tokenizer_config.json",
    ],
)
PY
```

`~/.cache/huggingface/hub/` 以下に約 6GB 保存される。

---

## 学習の実行

### 動作確認（5ステップだけ走らせる）

```bash
python train_lora.py --max-steps 5
```

### 本番学習（1エポック / 1000サンプル）

```bash
python train_lora.py
```

- 125ステップ = batch_size=1 × grad_accum=8 × 1000サンプル
- M2 Max で**約13分**
- 出力先: `output/llama32-3b-alpaca-ja-lora/adapter_model.safetensors` (18MB)

### 主な学習設定

| 項目 | 値 |
|---|---|
| ベースモデル | `meta-llama/Llama-3.2-3B-Instruct` |
| データセット | Alpaca-JA (cleaned) から1000サンプル |
| CUTOFF_LEN | 256 |
| LoRA rank (r) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| target modules | `q_proj, k_proj, v_proj, o_proj` |
| 精度 | bf16 (MPS) |
| batch / grad accum | 1 / 8 |
| learning rate | 2e-4 |
| optimizer | adamw_torch |
| epochs | 1 |
| trainable params | 約 459万 (全体の 0.14%) |

---

## 推論

学習済みアダプターで応答生成:

```bash
python infer.py --prompt "健康維持のための3つのコツを教えてください。"
```

比較のためにベースモデルだけで動かす:

```bash
python infer.py --prompt "健康維持のための3つのコツを教えてください。" --no-adapter
```

### 出力例（1エポック学習後）

**ベースモデル**:
```
1.  **定期的な運動**: 運動は、心臓と血管の健康を維持するのに役立ちます。
    週に少なくとも3回、30分程度の運動をして…
2.  **健康的な食事**: …
```

**LoRA fine-tuned**（Alpaca形式を獲得）:
```
健康を維持するには、3つの重要なコツがあります。
1) regular exercise:定期的な運動は、心臓と血管の健康を維持し…
2)健康的な食事:健康的な食事は、エネルギーを維持し…
3)充分の睡眠:睡眠は、体を修復し、健康を維持するのに役立ちます。
```

Alpaca風の簡潔なフォーマットに寄っている。一方で英語混在など軽量学習の限界も出ている（`NUM_SAMPLES`や`NUM_EPOCHS`を増やせば改善）。

---

## ファイル構成

```
llama-fc/
├── README.md
├── requirements.txt
├── .python-version                # pyenv 用 (3.11.9)
├── train_lora.py                  # 学習スクリプト
├── infer.py                       # 推論スクリプト
├── data/
│   └── alpaca_cleaned_ja.json     # データセット (24MB, gitignore推奨)
├── output/
│   └── llama32-3b-alpaca-ja-lora/ # 学習結果（LoRAアダプター）
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       └── ...
└── Llama_FT_env/                  # venv (gitignore必須)
```

---

## Apple Silicon 向けに変えたポイント（記事との差分）

| 項目 | 記事 (Windows + RTX 3090) | このリポジトリ (macOS M2 Max) |
|---|---|---|
| Python | 3.9.7 | 3.11.9 |
| torch | `2.5.1+cu121` (CUDA) | `2.5.1` (MPSビルド) |
| bitsandbytes | `0.45.0` (4bit量子化) | **除外**（arm64 macOS非対応） |
| 精度 | 4bit / QLoRA | **bf16 LoRA** |
| デバイス | CUDA | MPS (Metal) |
| peft | 0.9.0 | 0.14.0 |
| 追加依存 | — | `accelerate`, `sentencepiece`, `protobuf` を明示 |

---

## 補足・次のステップ

- 品質を上げたい → `train_lora.py` 冒頭の `NUM_EPOCHS`, `NUM_SAMPLES` を増やす（3エポック × 10000サンプルで所要時間は比例して伸びる）
- 学習経過をブラウザで見たい → `train_lora.py` の `report_to="none"` を `"wandb"` に変更し、`wandb login` してから実行
- 量子化して軽量化したい → llama.cpp の GGUF 変換 or `mlx-lm` への変換
