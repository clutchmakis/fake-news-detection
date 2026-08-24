import torch
import pandas as pd
import time
from pathlib import Path
from transformers import pipeline, AutoTokenizer
from datasets import Dataset
from tqdm import tqdm
from IPython.display import display
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ----------------------------------------------------
# 1) Load the dataset (TEST MODE: Only 10 samples)
# ----------------------------------------------------
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "Whole_dataset_train.csv")
df["text"] = df["text"].fillna("").astype(str)
df["label"] = df["label"].replace({1: "Fake", 0: "Real"})

# TEST MODE: Select first 10 samples
df = df.head(100).copy()  # Reduced to 10 for quick testing

# ----------------------------------------------------
# 2) Initialize model and tokenizer
# ----------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
tokenizer.pad_token_id = tokenizer.eos_token_id

pipe = pipeline(
    "text-generation",
    model="meta-llama/Llama-3.2-3B",
    tokenizer=tokenizer,
    device="cuda" if torch.cuda.is_available() else "cpu",
    max_new_tokens=256,
    temperature=0.1,
    top_p=1.0,
    pad_token_id=tokenizer.eos_token_id,
)

dataset = Dataset.from_pandas(df[["text", "label"]])

# ----------------------------------------------------
# 3) Generate responses with timing
# ----------------------------------------------------
all_responses = []
start_time = time.time()

for idx, item in enumerate(tqdm(dataset, desc="Generating Predictions")):
    # Start timer for this sample
    sample_start = time.time()

    prompt = (
        "System: You are an AI that will analyze the text.\n "
        f"User:\nText: {item['text']}\n"
        "Generate a response in exactly four steps.\n"
        "Ensure the response concludes precisely with 'Answer: Real' or 'Answer: Fake' without deviation.\n"
        "Steps:\n"
        "1) Identify entities and events.\n"
        "2) Evaluate factuality.\n"
        "3) Analyze contextual consistency.\n"
        "4) Final classification: 'Answer: Real' or 'Answer: Fake'.\n\n"
    )

    # Generate response
    response = pipe(prompt)[0]["generated_text"]

    # Post-processing
    response = response.replace("System:", "").replace("User:", "")
    step_marker = "(no more commentary)"
    idx_marker = response.find(step_marker)
    if idx_marker != -1:
        response = response[idx_marker:].strip()

    all_responses.append(response)

    # Timing metrics
    elapsed = time.time() - start_time
    avg_time = elapsed / (idx + 1)
    remaining = avg_time * (len(dataset) - (idx + 1))

    tqdm.write(
        f"Sample {idx + 1}/{len(dataset)} | "
        f"Elapsed: {elapsed:.2f}s | "
        f"Avg: {avg_time:.2f}s/sample | "
        f"ETA: {remaining:.2f}s",
        end="\r",
    )

total_time = time.time() - start_time


# ----------------------------------------------------
# 4) Parse answers and calculate metrics
# ----------------------------------------------------
def extract_classification(text: str) -> str:
    marker = "Answer:"
    idx = text.find(marker)
    if idx == -1:
        return "UNKNOWN"
    classification = text[idx + len(marker) :].split()[0].strip("'\",.!?")
    return classification


parsed_answers = [extract_classification(resp) for resp in all_responses]
actual_labels = df["label"].tolist()

# Convert to binary for metrics (Fake=1, Real=0)
y_true = [1 if label.lower() == "fake" else 0 for label in actual_labels]
y_pred = [
    1 if pred.lower() == "fake" else 0 if pred.lower() in ["real", "fake"] else -1
    for pred in parsed_answers
]

# Filter out UNKNOWN predictions for metrics
valid_idx = [i for i, pred in enumerate(y_pred) if pred != -1]
y_true_filtered = [y_true[i] for i in valid_idx]
y_pred_filtered = [y_pred[i] for i in valid_idx]

# Calculate metrics
accuracy = (
    sum(1 for p, a in zip(y_pred_filtered, y_true_filtered) if p == a) / len(y_true_filtered) * 100
)
precision = precision_score(y_true_filtered, y_pred_filtered, zero_division=0)
recall = recall_score(y_true_filtered, y_pred_filtered, zero_division=0)
f1 = f1_score(y_true_filtered, y_pred_filtered, zero_division=0)
cm = confusion_matrix(y_true_filtered, y_pred_filtered)

# ----------------------------------------------------
# 5) Print comprehensive results
# ----------------------------------------------------
print("\n" + "=" * 50)
print(f"Total Time: {total_time:.2f}s ({len(dataset)} samples)")
print(f"Throughput: {len(dataset) / total_time:.2f} samples/s")
print("\n" + "-" * 20 + " Metrics " + "-" * 20)
print(f"Accuracy: {accuracy:.2f}%")
