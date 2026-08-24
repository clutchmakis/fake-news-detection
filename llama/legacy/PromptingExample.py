import torch
import pandas as pd
from pathlib import Path
from transformers import pipeline, AutoTokenizer
from datasets import Dataset

# ----------------------------------------------------
# 1) Load the dataset (TEST MODE: Only 100 samples)
# ----------------------------------------------------
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "Whole_dataset_train.csv")
df["text"] = df["text"].fillna("").astype(str)
df["label"] = df["label"].replace({1: "Fake", 0: "Real"})

# TEST MODE: Select first 100 samples
df = df.head(1).copy()

# Build a HuggingFace Dataset
dataset = Dataset.from_pandas(df[["text", "label"]])

# ----------------------------------------------------
# 2) Initialize model and tokenizer
# ----------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
# Ensure pad token is defined
tokenizer.pad_token_id = tokenizer.eos_token_id

pipe = pipeline(
    "conversational",
    model="meta-llama/Llama-3.2-3B",
    tokenizer=tokenizer,
    device="cuda" if torch.cuda.is_available() else "cpu",
    max_new_tokens=1024,
    temperature=0.1,
    top_p=1.0,
    pad_token_id=tokenizer.eos_token_id,
    return_full_text=False,
)

# ----------------------------------------------------
# 3) Generate and print a single response (sample #0)
# ----------------------------------------------------
item = dataset[0]

prompt = (
    "System: You are an AI that will analyze the text.\n"
    f"User:\nText: {item['text']}\n"
    "Generate a response in exactly four steps.\n"
    "Ensure the response concludes precisely with 'Answer: Real' or 'Answer: Fake'.\n"
    "Steps:\n"
    "  1) Identify entities and events.\n"
    "  2) Evaluate factuality.\n"
    "  3) Analyze contextual consistency.\n"
    "  4) Final classification: 'Answer: Real' or 'Answer: Fake'.\n\n"
)

# Generate
response = pipe(prompt)[0]["generated_text"]

# Optionally strip off any leading "System:" or "User:" tokens
response = response.replace("System:", "").replace("User:", "").strip()

print("---- Generated Response for Sample 0 ----")
print(response)
print("---- End of Response ----")
