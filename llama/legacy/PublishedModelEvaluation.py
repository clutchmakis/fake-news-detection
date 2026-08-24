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


import torch

print(torch.cuda.is_available())  # Should print True
print(torch.cuda.current_device())
print(torch.cuda.get_device_name(torch.cuda.current_device()))


# Load the dataset
# df = pd.read_csv('/run/media/barakis/HDD/Fake_news_files/Files/Datasets/Fake_news_splits/split_fake_4.csv')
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
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

pipe = pipeline(
    "text-generation",
    model="Obamakis/1B_finetuned_llama3.2",
    max_new_tokens=256,  # Allow generating more tokens
    # max_length=1024,     # Increase maximum input length
    pad_token_id=tokenizer.eos_token_id,  # Set the pad token
    temperature=0.7,  # Add temperature for more focused outputs
    top_p=0.9,  # Add nucleus sampling for more focused outputs
)

dataset = Dataset.from_pandas(input)

test_dataset = dataset.select(range(10))

# Generate responses
responses = []
for item in tqdm(dataset, desc="Processing dataset"):
    prompt = f"System: You are an AI that distinguishes real from fake news answers, answer only with Real or Fake, dont write anything else, dont explain anything, the format should be like this 'Answer: Fake' or 'Answer: Real', dont hallucinate.\nUser: title: {item['title']}, text: {item['text']}. Distinct whether the text is real or fake news:"
    response = pipe(prompt)
    generated_text = response[0]["generated_text"][len(prompt) :].strip()
    responses.append(generated_text)


# Extract the classifications from the responses
def extract_classifications(responses):
    classifications = []
    for response in responses:
        try:
            # Get text after "Answer:" and before period/newline
            answer = response.split("Answer:")[1].split(".")[0].split("\n")[0].strip()
            classifications.append(answer)
        except IndexError:
            continue
    return classifications


# Apply to responses
clean_list = extract_classifications(responses)


# Function to calculate similarity
def calculate_similarity(predictions, actual_labels):
    try:
        # Ensure inputs are valid
        if not predictions or not len(actual_labels):
            return 0.0

        # Ensure same length
        predictions = predictions[: len(actual_labels)]

        # Convert to same case for comparison
        predictions = [str(p).lower() for p in predictions]
        actual_labels = [str(l).lower() for l in actual_labels]

        # Calculate matches
        matches = sum(1 for p, a in zip(predictions, actual_labels) if p == a)

        # Calculate and return percentage
        return (matches / len(predictions)) * 100

    except Exception as e:
        print(f"Error in calculation: {e}")
        return 0.0


# Test with debug info
display("Predictions:", clean_list[:5])
display("Actual labels:\n", df["label"].head())
similarity = calculate_similarity(clean_list, df["label"])
display(f"Similarity Score: {similarity:.2f}%")
