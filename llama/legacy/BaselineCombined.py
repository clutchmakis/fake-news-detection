import torch
import pandas as pd
from transformers import pipeline, AutoTokenizer
from tqdm import tqdm
import time
from pathlib import Path
from IPython.display import display

# Load and preprocess data
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "Whole_dataset_train.csv")
df["text"] = df["text"].fillna("").astype(str)

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
tokenizer.pad_token = tokenizer.eos_token  # Set pad token

# Create pipeline
pipe = pipeline(
    "text-generation",
    model="meta-llama/Llama-3.2-3B",
    tokenizer=tokenizer,
    device="cuda" if torch.cuda.is_available() else "cpu",
    max_new_tokens=10,  # Reduced since we only need "Real"/"Fake"
    temperature=0.1,
    top_p=1.0,
    pad_token_id=tokenizer.eos_token_id,
)

# Prepare test data (first 10 samples for quick testing)
test_df = df.copy()
test_df["labels"] = test_df["label"].replace({1: "Fake", 0: "Real"})  # Convert labels


def generate_response(row):
    prompt = (
        "System: Classify this news as 'Real' or 'Fake'. Answer only with 'Answer: Real' or 'Answer: Fake'.\n"
        f"User: Text: {row['text']}\nClassification:"
    )
    try:
        response = pipe(prompt)
        return response[0]["generated_text"].replace(prompt, "").strip()
    except Exception as e:
        print(f"Error generating response: {e}")
        return "Error"


# Generate predictions with a progress bar
def generate_predictions(df):
    predictions = []
    start_time = time.time()  # Start timer
    for row in tqdm(df.itertuples(), total=len(df), desc="Generating Predictions"):
        response = generate_response(row._asdict())
        predictions.append(response)

        # Calculate elapsed and remaining time
        elapsed_time = time.time() - start_time
        avg_time_per_sample = elapsed_time / (len(predictions))
        remaining_time = avg_time_per_sample * (len(df) - len(predictions))

    return predictions


# Generate predictions
test_df["predictions"] = generate_predictions(test_df)


# Extract clean answers
def extract_answer(response):
    try:
        if "Answer:" in response:
            return response.split("Answer:")[1].split()[0].strip()
        return response.split()[0].strip()  # Fallback
    except:
        return "Error"


test_df["clean_pred"] = test_df["predictions"].apply(extract_answer)


# Calculate accuracy
def calculate_accuracy(df):
    correct = (df["clean_pred"].str.lower() == df["labels"].str.lower()).sum()
    return (correct / len(df)) * 100


accuracy = calculate_accuracy(test_df)
print(f"\nTest Accuracy: {accuracy:.2f}%")
display(test_df[["labels", "predictions", "clean_pred"]])
