# Description: This script is used to fine-tune the model on the AI-Human dataset.
import torch
import pandas as pd
from trl import SFTTrainer
from transformers import TrainingArguments, AutoTokenizer, AutoModelForCausalLM
from unsloth import is_bfloat16_supported, FastLanguageModel
from datasets import load_dataset, Dataset, DatasetDict
from sklearn.model_selection import train_test_split


max_seq_length = 2048  # Choose any! We auto support RoPE Scaling internally!
dtype = None  # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
load_in_4bit = False  # Use 4bit quantization to reduce memory usage. Can be False.


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="meta-llama/Llama-3.2-3B-Instruct",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
    # token = "hf_...", # use one if using gated models like meta-llama/Llama-2-7b-hf
)

model = FastLanguageModel.get_peft_model(
    model,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0.0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
    use_rslora=True,
    loftq_config=None,
)

jsonl_path = "ai_human_dataset.jsonl"
df = load_dataset("json", data_files={"train": jsonl_path}, split="train")

df = df.to_pandas()

train_df, test_df = train_test_split(df, test_size=0.1, random_state=3407)
train_df, validation_df = train_test_split(train_df, test_size=0.1, random_state=3407)

train_df = train_df.drop(columns=["Unnamed: 0"], errors="ignore")
validation_df = validation_df.drop(columns=["Unnamed: 0"], errors="ignore")
test_df = test_df.drop(columns=["Unnamed: 0"], errors="ignore")

# Convert splits back to Dataset format
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(validation_df)
test_dataset = Dataset.from_pandas(test_df)


def tokenize_function(examples):
    return tokenizer(examples["input"], padding="max_length", truncation=True, max_length=2048)


# Tokenize datasets
# train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=["input", "instruction", "output"])
# val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=["input", "instruction", "output"])
test_dataset = test_dataset.map(
    tokenize_function, batched=True, remove_columns=["input", "instruction", "output"]
)


trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,  # Include validation dataset here
    dataset_text_field="input",
    max_seq_length=max_seq_length,
    dataset_num_proc=1,
    packing=False,  # Can make training 5x faster for short sequences.
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        num_train_epochs=1,  # Set this for 1 full training run.
        # max_steps = 20,
        learning_rate=2e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="outputs",
        report_to="none",  # Use this for WandB etc
    ),
)

# @title Show current memory stats
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"{start_gpu_memory} GB of memory reserved.")

##Before training: Record initial GPU memory usage
start_memory = torch.cuda.memory_reserved(0)
start_memory_gb = start_memory / (1024**3)  # Convert to GB

# Print initial GPU memory stats
gpu_properties = torch.cuda.get_device_properties(0)
total_memory_gb = gpu_properties.total_memory / (1024**3)
print(f"GPU: {gpu_properties.name}, Total Memory: {total_memory_gb:.2f} GB")
print(f"Initial Memory Reserved: {start_memory_gb:.2f} GB")

# Train the model and record training stats
trainer_stats = trainer.train()

# After training: Record final GPU memory usage
end_memory = torch.cuda.memory_reserved(0)
end_memory_gb = end_memory / (1024**3)  # Convert to GB

# Calculate memory usage during training
memory_used_gb = end_memory_gb - start_memory_gb
memory_used_percentage = (end_memory / gpu_properties.total_memory) * 100

# Print training stats and memory usage
train_time_seconds = trainer_stats.metrics["train_runtime"]
train_time_minutes = train_time_seconds / 60
print(f"Training Time: {train_time_seconds:.2f} seconds ({train_time_minutes:.2f} minutes)")
print(f"Peak Memory Reserved: {end_memory_gb:.2f} GB")
print(f"Memory Used for Training: {memory_used_gb:.2f} GB")
print(f"Memory Used Percentage: {memory_used_percentage:.2f}%")


# Evaluate the model on the test dataset
print("Evaluating model on test dataset...")
test_results = trainer.evaluate(eval_dataset=test_dataset)

# Print test results
print("Test Results:", test_results)


# Define the directory to save the model and tokenizer
save_directory = "outputs"

# Save the trained model
model.save_pretrained(save_directory)

# Save the tokenizer
tokenizer.save_pretrained(save_directory)

print(f"Model and tokenizer saved to {save_directory}")
