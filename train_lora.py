"""
Llama-3.2-3B-Instruct を Alpaca-JA でLoRA fine-tuning するスクリプト。

参考記事: https://note.com/izai/n/n215ef44f6594
差分: Apple Silicon (MPS) 向けに bitsandbytes / 4bit量子化を使わず bf16 LoRA で学習。

使い方:
    # smoke test: 10ステップだけ走らせて動作確認
    Llama_FT_env/bin/python train_lora.py --max-steps 10

    # 本番: 1エポック (1000サンプル, batch=1, grad_accum=8 → 125ステップ)
    Llama_FT_env/bin/python train_lora.py
"""

from __future__ import annotations

import argparse
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
DATASET_PATH = "data/alpaca_cleaned_ja.json"
OUTPUT_DIR = "output/llama32-3b-alpaca-ja-lora"

NUM_SAMPLES = 1000
CUTOFF_LEN = 256

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

BATCH_SIZE = 1
GRAD_ACCUM = 8
LEARNING_RATE = 2e-4
NUM_EPOCHS = 1


def build_prompt(instruction: str, inp: str) -> str:
    """Alpaca方式のプロンプト（日本語）を組み立てる。"""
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


def make_tokenize_fn(tokenizer):
    def tokenize(example):
        prompt = build_prompt(example["instruction"], example["input"])
        full = prompt + example["output"] + tokenizer.eos_token
        tokens = tokenizer(
            full,
            truncation=True,
            max_length=CUTOFF_LEN,
            padding=False,
            return_tensors=None,
        )
        # プロンプト部分はloss計算から除外する（応答トークンだけで学習）
        prompt_tokens = tokenizer(
            prompt,
            truncation=True,
            max_length=CUTOFF_LEN,
            padding=False,
            return_tensors=None,
        )
        prompt_len = len(prompt_tokens["input_ids"])
        labels = list(tokens["input_ids"])
        for i in range(min(prompt_len, len(labels))):
            labels[i] = -100
        tokens["labels"] = labels
        return tokens

    return tokenize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="正の値を指定するとこのステップ数だけで学習終了（smoke test用）",
    )
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[info] device: {device}")
    print(f"[info] torch: {torch.__version__}")

    print(f"[info] loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"[info] loading dataset: {DATASET_PATH}")
    ds = load_dataset("json", data_files=DATASET_PATH, split="train")
    ds = ds.shuffle(seed=42).select(range(args.num_samples))
    ds = ds.map(make_tokenize_fn(tokenizer), remove_columns=ds.column_names)
    print(f"[info] training samples: {len(ds)}")

    print(f"[info] loading model: {MODEL_ID} (bf16)")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    )
    model.to(device)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=NUM_EPOCHS,
        max_steps=args.max_steps,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        bf16=True,  # M2+ の MPS は bf16 対応
        fp16=False,
        optim="adamw_torch",
        report_to="none",  # wandb は後段で有効化
        dataloader_pin_memory=False,
        remove_unused_columns=False,
    )

    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, return_tensors="pt")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        data_collator=collator,
    )

    print("[info] training start")
    trainer.train()

    print(f"[info] saving adapter to {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[info] done")


if __name__ == "__main__":
    main()
