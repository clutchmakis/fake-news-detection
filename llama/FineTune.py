"""Unsloth LoRA fine-tuning used by the sequential Llama experiments."""

import argparse

import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported

PROMPT = """You are an AI that distinguishes real from fake news. Answer only Real or Fake.

### Input:
{text}

### Response:
{label}"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="base model or previous adapter")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=float, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("the 4-bit Unsloth experiment requires CUDA")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_length, dtype=None, load_in_4bit=True
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.35,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "up_proj",
            "down_proj",
            "o_proj",
            "gate_proj",
        ],
        use_rslora=True,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    frame = pd.read_csv(args.train_csv)
    train, validation = train_test_split(
        frame, test_size=0.1, random_state=args.seed, stratify=frame["label"]
    )

    def convert(part: pd.DataFrame) -> Dataset:
        labels = part["label"].map({0: "Real", 1: "Fake"}).fillna(part["label"].astype(str))
        texts = [
            PROMPT.format(text=text, label=label) + tokenizer.eos_token
            for text, label in zip(part["text"].astype(str), labels, strict=True)
        ]
        return Dataset.from_dict({"text": texts})

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=convert(train),
        eval_dataset=convert(validation),
        dataset_text_field="text",
        max_seq_length=args.max_length,
        packing=True,
        args=TrainingArguments(
            output_dir=f"{args.output_dir}/trainer",
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=8,
            learning_rate=1e-3,
            eval_strategy="epoch",
            save_strategy="epoch",
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            optim="adamw_8bit",
            seed=args.seed,
            report_to="tensorboard",
        ),
    )
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
