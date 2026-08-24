# Fake News Detection

Code accompanying [*Language Models for Disinformation Detection: To be Large or to be Small?*](https://doi.org/10.1109/AICCSA66935.2025.11315272).

The maintained workflow prepares the data, fine-tunes XLM-RoBERTa with LoRA, merges the adapter, and evaluates incremental whole-model magnitude or superweight pruning. The `llama/` directory contains the Llama baseline, prompting, fine-tuning, and evaluation experiments.

## Setup

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install the optional Llama dependencies with `pip install -e ".[llama]"`. The Llama experiments require access to the gated model weights and a suitable CUDA GPU.

## Datasets

- [ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)
- [VLPFN dataset files](https://www.dropbox.com/scl/fo/1kf2up2ge0v13izbr7z2e/h?dl=0&rlkey=xzhm0dbmqevee8f76asz5cyuw) and [paper](https://arxiv.org/abs/2403.18249)
- [LIAR](https://huggingface.co/datasets/ucsbnlp/liar), used only for supplemental evaluation

New York Times-style and scientific-style synthetic variants were generated with the OpenAI API to increase the linguistic diversity of the dataset. Their generation code and generated files are not included; see the paper for details of their generation and use.

## Main commands

```bash
fake-news-detection prepare --isot-dir /path/to/ISOT --vlpfn /path/to/VLPFN --output-dir data
fake-news-detection train --train-csv data/train.csv --output-dir experiments/xlm-roberta
fake-news-detection evaluate --checkpoint experiments/xlm-roberta/merged --data-csv data/test.csv
fake-news-detection prune --checkpoint experiments/xlm-roberta/merged --test-csv data/test.csv --output-dir experiments/magnitude --method magnitude --sparsities .1 .2 .3 .4 .5 .6 .7 .8 .9
fake-news-detection prune --checkpoint experiments/xlm-roberta/merged --train-csv data/train.csv --test-csv data/test.csv --output-dir experiments/superweights --method superweights --sparsities .1 .2 .3 .4 .5 .6 .7 .8 .9
```

Pruning sets selected weights to zero. It does not by itself reduce a dense checkpoint's file size or make ordinary dense inference faster.

The original experiments were conducted in an academic computing environment using an NVIDIA A40 GPU. Exact reproduction may depend on access to comparable hardware, compatible software versions, gated model weights, the OpenAI-generated synthetic datasets, and the same source-data versions.

## Citation

Please cite the paper using the metadata in [`CITATION.cff`](CITATION.cff).
