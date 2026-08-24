import argparse
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import login
from unsloth import FastLanguageModel

MAX_SEQUENCE_LENGTH = 10_000
PROMPT = """You are an AI that distinguishes real from fake news. Answer only with Real or Fake.

### Input:
{text}

### Response:
"""


def load_model(adapter, max_length):
    if not torch.cuda.is_available():
        raise RuntimeError("This 4-bit Unsloth experiment requires a CUDA GPU")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter),
        max_seq_length=max_length,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    return FastLanguageModel.for_inference(model), tokenizer


def classify(adapter, data_csv, limit=10, max_length=MAX_SEQUENCE_LENGTH):
    model, tokenizer = load_model(adapter, max_length)
    frame = pd.read_csv(data_csv).head(limit)
    frame["text"] = frame["text"].fillna("").astype(str)
    predictions = []
    for text in frame["text"]:
        inputs = tokenizer(
            PROMPT.format(text=text), return_tensors="pt", truncation=True, max_length=max_length
        ).to("cuda")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        generated = tokenizer.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        predictions.append(generated)
    frame["prediction"] = predictions
    print(frame[["label", "prediction"]].to_string(index=False))


def push(adapter, repo, max_length):
    login()
    model, tokenizer = load_model(adapter, max_length)
    model.push_to_hub(repo, commit_message="Initial commit")
    tokenizer.push_to_hub(repo, commit_message="Initial commit")


def main():
    parser = argparse.ArgumentParser(description="Load the final sequential Llama adapter")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data-csv", type=Path)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=MAX_SEQUENCE_LENGTH)
    parser.add_argument("--push", metavar="REPOSITORY")
    arguments = parser.parse_args()
    if arguments.limit < 1:
        parser.error("--limit must be positive")
    if arguments.push:
        push(arguments.adapter, arguments.push, arguments.max_length)
    else:
        if arguments.data_csv is None:
            parser.error("--data-csv is required unless --push is used")
        classify(arguments.adapter, arguments.data_csv, arguments.limit, arguments.max_length)


if __name__ == "__main__":
    main()
