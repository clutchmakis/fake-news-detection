import pandas as pd
import torch
from pathlib import Path
from transformers import TrainingArguments, AutoTokenizer, AutoModelForCausalLM, TextStreamer
from datasets import load_dataset, Dataset, DatasetDict
import seaborn as sns
import matplotlib.pyplot as plt

plt.style.use("ggplot")
import torch
from trl import SFTTrainer
from sklearn.model_selection import train_test_split
from unsloth.chat_templates import get_chat_template
from unsloth import FastLanguageModel
from unsloth import is_bfloat16_supported


# Warnings
import warnings

warnings.filterwarnings("ignore")


# ----------------------------------------------------
max_seq_length = 10000
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="meta-llama/Llama-3.2-3B",
    # model_name = "/home/barakis/Projects/Fake_News_Detection/models/llama/split3_3_nyt",
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=True,
    temperature=0.1,  # Add temperature for more focused outputs
    top_p=0.9,  # Add nucleus sampling for more focused outputs
    local_files_only=True,
)


model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0.35,
    target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "down_proj", "o_proj", "gate_proj"],
    use_rslora=True,
    use_gradient_checkpointing="unsloth",
    random_state=32,
    loftq_config=None,
)

print(model.print_trainable_parameters())

data_prompt = """You are an AI that distinguishes real from fake news answers, answer only with Real or Fake, dont write anything else, dont explain anything, the format should be like this 'Fake' or 'Real', dont hallucinate."

### Input:
{}

### Response:
{}"""

EOS_TOKEN = tokenizer.eos_token


def formatting_prompt(examples):
    # Check if 'content' or 'text' is the column name
    input_column = "text" if "text" in examples else "content"
    output_column = "label"

    inputs = examples[input_column]
    outputs = examples[output_column]

    texts = []
    for input_, output in zip(inputs, outputs):
        text = data_prompt.format(input_, output) + EOS_TOKEN
        texts.append(text)
    return {
        "text": texts,
    }


# Remember to change the dataset name We are at First iteration
# dataset = pd.read_csv('/run/media/barakis/HDD/Fake_news_files/Files/Datasets/Fake_news_splits/split_fake_3.csv')

# dataset = pd.read_csv('/run/media/barakis/HDD/Fake_news_files/Files/Datasets/VPL_splits/split_vpl_3.csv')
# YES 2 are 'split' and the others are 'splits'
# dataset = pd.read_csv('/run/media/barakis/HDD/Fake_news_files/Files/Datasets/Nyt_split/split_nyt_3.csv')
dataset = pd.read_csv(
    Path(__file__).resolve().parents[1] / "data" / "splits" / "sci" / "split_sci_3.csv"
)


# Split the dataset into train(~90%), validation(10)
train_df, validation_df = train_test_split(dataset, test_size=0.1, random_state=3407)
train_df = train_df.drop(columns=["Unnamed: 0"], errors="ignore")
validation_df = validation_df.drop(columns=["Unnamed: 0"], errors="ignore")

# Convert splits back to Dataset format
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(validation_df)

train_dataset = train_dataset.map(
    formatting_prompt, remove_columns=train_dataset.column_names, batched=True
)

val_dataset = val_dataset.map(
    formatting_prompt, remove_columns=val_dataset.column_names, batched=True
)


# Training
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=2,
    packing=True,
    args=TrainingArguments(
        learning_rate=0.001,
        lr_scheduler_type="linear",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        num_train_epochs=50,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        warmup_steps=10,
        output_dir="output",
        seed=0,
    ),
)

trainer.train()

model.save_pretrained("/home/barakis/Projects/Fake_News_Detection/models/llama/split3_4_sci")
tokenizer.save_pretrained("/home/barakis/Projects/Fake_News_Detection/models/llama/split3_4_sci")
