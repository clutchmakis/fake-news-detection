# Future enhancements

- Add a sparse storage format and compatible sparse runtime if pruning must reduce checkpoint size or inference latency.
- Investigate structured removal of attention heads, neurons, or channels as a separate experiment; it is not equivalent to the paper's unstructured zeroing.
- Detect semantic near-duplicates in addition to normalized exact duplicates.
- Publish dataset manifests and hashes for the exact paper inputs when redistribution permits it.
- Add an environment lock or container validated on an NVIDIA A40.
- Recover the missing intermediate Llama splits and AI-human JSONL schema, then replace the archived scripts with reproducible commands.
- Document the OpenAI model version and prompts used for synthetic generation if those original experiment records become available.
