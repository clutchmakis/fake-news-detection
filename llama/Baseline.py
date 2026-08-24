"""Direct and structured prompting baselines retained from the paper experiments."""

import argparse
import json

import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DIRECT = "Classify this news as Real or Fake. Answer with one word.\n\n{text}\n\nAnswer:"
STRUCTURED = """Classify this news as Real or Fake.
1. Identify the main claim.
2. Consider the language and internal consistency.
3. Decide the label.
End with exactly `Label: Real` or `Label: Fake`.

News:
{text}
"""


def label_from_output(output: str) -> int | None:
    tail = output.casefold().rsplit("label:", 1)[-1]
    if "fake" in tail:
        return 1
    if "real" in tail:
        return 0
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-csv", required=True)
    parser.add_argument("--prompt", choices=("direct", "structured"), default="direct")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("the 4-bit Llama baseline requires CUDA")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True),
    )
    frame = pd.read_csv(args.data_csv)
    if args.limit:
        frame = frame.head(args.limit)
    prompt = DIRECT if args.prompt == "direct" else STRUCTURED
    predictions, responses = [], []
    for text in frame["text"].fillna("").astype(str):
        inputs = tokenizer(
            prompt.format(text=text),
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        response = tokenizer.decode(
            generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        responses.append(response)
        predictions.append(label_from_output(response))

    frame["response"], frame["prediction"] = responses, predictions
    frame.to_csv(args.output, index=False)
    valid = frame["prediction"].notna()
    result = {
        "rows": len(frame),
        "parsed_rows": int(valid.sum()),
        "accuracy": accuracy_score(frame.loc[valid, "label"], frame.loc[valid, "prediction"])
        if valid.any()
        else None,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
