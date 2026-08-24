import torch
import pandas as pd
import time
from trl import SFTTrainer
from transformers import TrainingArguments, AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline
from datasets import load_dataset, Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers.pipelines.pt_utils import KeyDataset
from tqdm.auto import tqdm
from tqdm import tqdm
from IPython.display import display
import numpy as np

# Load the dataset
df_fake = pd.read_csv(
    "/run/media/barakis/HDD/Fake_news_files/Files/Datasets/Full_datasets/Fake.csv"
)
df_real = pd.read_csv(
    "/run/media/barakis/HDD/Fake_news_files/Files/Datasets/Full_datasets/True.csv"
)

# Drop the subject and date columns
df_fake.drop(["subject", "date"], axis=1, inplace=True)
df_real.drop(["subject", "date"], axis=1, inplace=True)

# Add a label column
df_fake["label"] = 1
df_real["label"] = 0

# Concatenate the two dataframes
df = pd.concat([df_fake, df_real], ignore_index=True)

# Split the data into input and label
input = df[["title", "text"]]
label = df["label"]

# Change the label fron 1 to 'Fake' and from 0 to 'True;
df["label"] = df["label"].replace({1: "Fake", 0: "Real"})

# Initialize the tokenizer (pick a model name or path)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")

pipe = pipeline(
    "text-generation",
    model="meta-llama/Llama-3.2-3B",
    max_new_tokens=256,  # Allow generating more tokens
    # max_length=1024,     # Increase maximum input length
    pad_token_id=tokenizer.eos_token_id,  # Set the pad token
    device="cuda",
    temperature=0.7,  # Add temperature for more focused outputs
    top_p=1.0,  # Add nucleus sampling for more focused outputs
)

dataset = Dataset.from_pandas(input)

# test_dataset = dataset.select(range(500))

# ----------------------------------------------------
# 3) Generate responses with minimal repetition
# ----------------------------------------------------
all_responses = []
for item in tqdm(dataset, desc="Processing dataset"):
    # A shorter system instruction + direct steps
    prompt = (
        "System: You are an AI that will analyze the text.\n "
        f"User: Title: {item['title']}\nText: {item['text']}\n"
        "Generate a response in exactly four steps.\n"
        "Ensure the response concludes precisely with 'Answer: Real' or 'Answer: Fake' without deviation.\n"
        "Do not restate or reference the input text.\n"
        "Steps:\n"
        "1) Identify all entities, locations, dates, and significant events.\n"
        "2) Evaluate factuality.\n"
        "3) Analyze contextual consistency.\n"
        "4) Provide a final classification: 'Answer: Real' or 'Answer: Fake' (no additional remarks).\n\n"
    )

    response = pipe(prompt)[0]["generated_text"]

    # --------------------
    # Post-processing
    # --------------------
    # 1) Remove any lines that start with "System:" or "User:"
    response = response.replace("System:", "").replace("User:", "")

    # 2) If the model repeated the entire instructions, try finding "1)" and slicing from there
    step_marker = "(no more commentary)"
    idx = response.find(step_marker)
    if idx != -1:
        response = response[idx:].strip()

    all_responses.append(response)

# ----------------------------------------------------
# 4) (Optional) Parse out 'Answer: Real' or 'Answer: Fake'
# ----------------------------------------------------

# def extract_classification(text: str) -> str:
#    """
#    Look for the substring 'Answer:' in the text,
#    and grab the next word (should be 'Real' or 'Fake').
#    Returns 'UNKNOWN' if not found.
#    """
#    marker = "Answer:"
#    idx = text.find(marker)
#    if idx == -1:
#        return "UNKNOWN"
#    after_marker = text[idx + len(marker):].strip()
#    # Grab the first token to avoid trailing punctuation
#    classification = after_marker.split()[0]
#    # Strip punctuation or quotes if any
#    classification = classification.strip("'\",.!?")
#    return classification


def extract_classification(text: str) -> str:
    """
    Look for 'Answer:' and grab the next word (e.g., 'Real' or 'Fake').
    Returns 'UNKNOWN' if not found or empty.
    """
    marker = "Answer:"
    idx = text.find(marker)
    if idx == -1:
        return "UNKNOWN"
    after_marker = text[idx + len(marker) :].strip()
    tokens = after_marker.split()
    if not tokens:
        return "UNKNOWN"
    classification = tokens[0].strip("'\",.!?")
    return classification


parsed_answers = [extract_classification(resp) for resp in all_responses]


# ----------------------------------------------------
# 5) Calculate similarity (accuracy) vs. ground truth
# ----------------------------------------------------
def calculate_accuracy(predictions, actual_labels):
    # Lowercase for direct comparison
    pred_lower = [p.lower() for p in predictions]
    actual_lower = [l.lower() for l in actual_labels]

    # Ensure same length
    n = min(len(pred_lower), len(actual_lower))
    matches = sum(1 for p, a in zip(pred_lower[:n], actual_lower[:n]) if p == a)
    return (matches / n) * 100 if n > 0 else 0.0


actual_labels = df["label"].tolist()
accuracy = calculate_accuracy(parsed_answers, actual_labels)

# ----------------------------------------------------
# 6) Print some results
# ----------------------------------------------------
print("Sample raw model outputs:")
for r in all_responses[:2]:
    print("---")
    print(r)

print("\nSample parsed answers:", parsed_answers[:10])
print("Sample actual labels:", actual_labels[:10])
print(f"Accuracy: {accuracy:.2f}%")
