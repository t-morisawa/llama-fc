"""
学習済みLoRAアダプターでLlamaを動かす推論スクリプト。

使い方:
    # 学習済みアダプターで推論
    Llama_FT_env/bin/python infer.py --prompt "健康維持のための3つのコツを教えてください。"

    # ベースモデルだけで推論（LoRAなし、比較用）
    Llama_FT_env/bin/python infer.py --prompt "..." --no-adapter
"""

from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
ADAPTER_DIR = "output/llama32-3b-alpaca-ja-lora"


def build_prompt(instruction: str, inp: str = "") -> str:
    if inp:
        return (
            "以下は、タスクを説明する指示と、追加の文脈を提供する入力の組み合わせです。"
            "要求を適切に満たす応答を書いてください。\n\n"
            f"### 指示:\n{instruction}\n\n### 入力:\n{inp}\n\n### 応答:\n"
        )
    return (
        "以下は、タスクを説明する指示です。要求を適切に満たす応答を書いてください。\n\n"
        f"### 指示:\n{instruction}\n\n### 応答:\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True, help="指示文")
    parser.add_argument("--input", default="", help="追加の入力（オプション）")
    parser.add_argument("--no-adapter", action="store_true", help="LoRAを適用せずベースだけで推論")
    parser.add_argument("--adapter-dir", default=ADAPTER_DIR)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[info] device: {device}")

    print(f"[info] loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[info] loading base model (bf16): {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    )

    if not args.no_adapter:
        print(f"[info] loading LoRA adapter: {args.adapter_dir}")
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    else:
        print("[info] running without adapter (base model only)")

    model.to(device)
    model.eval()

    prompt = build_prompt(args.prompt, args.input)
    print("-" * 60)
    print(prompt, end="")
    print("-" * 60)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    print(generated)
    print("-" * 60)


if __name__ == "__main__":
    main()
