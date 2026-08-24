# Notes

- The paper and some original filenames say RoBERTa, while the implementation uses `FacebookAI/xlm-roberta-base`.
- Dataset labels are consistently `0 = Real` and `1 = Fake`. Exact normalized duplicates are removed before a stratified group split; duplicate texts with conflicting labels are removed entirely.
- The paper describes pruning half of the model weights, not pruning only LoRA parameters. The maintained workflow therefore merges the LoRA adapter and applies global unstructured pruning to every multi-dimensional model weight. Biases, LayerNorm scales, and other one-dimensional parameters are excluded.
- Magnitude pruning ranks weights by absolute value. Superweight pruning uses absolute weight multiplied by the mean absolute input activation for linear layers, protects the highest-scoring weights in each such layer, and uses magnitude for other prunable tensors. The sample seed, input hash, coordinates, and scores are saved with the run.
- "Pruning" here means setting weights to zero and saving masks. Dense parameter counts, checkpoint size, and normal dense inference cost remain essentially unchanged.
- LIAR evaluation is supplemental and was not part of the paper's main dataset protocol. Its six labels are mapped to binary classes: labels 0–2 are fake and 3–5 are real.
- The synthetic New York Times-style and scientific-style datasets were produced with the OpenAI API. The generation code and generated datasets are not included.
- Several original Llama experiments depend on intermediate splits or an AI-human JSONL file that was not available during migration. Those direct notebook conversions are kept under `llama/legacy/`; the maintained entry points use explicit paths and do not execute on import.
