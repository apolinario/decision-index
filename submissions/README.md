# Decision Index submissions

| Model | Model repository | Public results | Engine and code revision | Hardware | Inference settings |
| --- | --- | --- | --- | --- | --- |
| LION | [SEAS-AI/LION](https://huggingface.co/SEAS-AI/LION/tree/c9e7bee87cfa07d8d779fd84493677155f0ee001) | [Public 0.3 scores.json](https://huggingface.co/datasets/SEAS-AI/LION-decision-index-results/blob/d2f9560bed5ceb62add5ddef0101028deaf064a6/runs/LION/scores.json) | `lion_engine:LIONEngine` at `c9e7bee87cfa07d8d779fd84493677155f0ee001` | 1 × NVIDIA GeForce RTX 4090 (24 GiB), 8 CPU threads | CUDA, BF16, `passes=2`, `max_length=32768`, `batch_size=32`, `token_budget=8192`, temperature 1.0, candidate order as supplied, isolated questions, no truncation |

**Training overlap disclosure.** Using matching source IDs and normalized question text, we confirmed that 6,242 of the 12,032 Public MMLU-Pro requests (51.88%) match questions used in LION's fine-tuning. The training mix also includes examples from the public GPQA Diamond, HLE, and MuSR pools. The overlap audit did not cover every training source. The Public index of 65.56 includes training overlap and should be interpreted accordingly.
