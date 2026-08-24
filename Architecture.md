# Project architecture

```mermaid
flowchart LR
    ISOT[ISOT]
    VLP[VLPFN]
    SYN[OpenAI-generated NYT/scientific variants]
    PREP[prepare]
    CLEAN[normalize, deduplicate, group split]
    TRAIN[train.csv]
    TEST[test.csv]

    ISOT --> PREP
    VLP --> PREP
    SYN --> PREP
    PREP --> CLEAN
    CLEAN --> TRAIN
    CLEAN --> TEST

    TRAIN --> LORA[XLM-RoBERTa LoRA training]
    LORA --> MERGE[merge adapter into base model]
    MERGE --> MAG[global magnitude pruning]
    MERGE --> SUPER[activation-aware superweight pruning]
    MAG --> STAGES[10–90% incremental zero masks]
    SUPER --> STAGES
    TEST --> EVAL[accuracy, precision, recall, F1, confidence]
    MERGE --> EVAL
    STAGES --> EVAL
    LIAR[LIAR supplemental data] --> EVAL

    TRAIN --> LB[Llama baseline / prompting]
    TRAIN --> LF[Llama LoRA fine-tuning]
    TEST --> LB
    LF --> LE[Llama adapter evaluation]
    TEST --> LE
```

The maintained Python package is under `src/fake_news_detection/`. Original exploratory Llama scripts with missing intermediate inputs are retained under `llama/legacy/` and are not part of the supported command-line workflow.
