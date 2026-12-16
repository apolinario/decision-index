# Public run submissions

| Model | Model and runtime | Results | Engine and kit | Hardware | Settings and limits | Public index | Verification |
|---|---|---|---|---|---|---:|---|
| Byte-Monarch-500M (460.82M, zero-attention, zero-tokenizer) | [DangerLabs/ByteMonarch-500m](https://huggingface.co/DangerLabs/ByteMonarch-500m) | [DangerLabs/bytemonarch-500m-results](https://huggingface.co/datasets/DangerLabs/bytemonarch-500m-results/tree/main/runs/bytemonarch-500m) | `decision_index_engine:ByteMonarchEngine`, [kit 25c6ec7](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d) | 1× NVIDIA GB10 (55W) | BF16 + FP32 dynamics scalars, `max_bytes=32768`, no truncation, bi-encoder for `K>10`, pairwise cross-encoder for `K<=10` & `noul` | 2.35 | [scores.json](https://huggingface.co/datasets/DangerLabs/bytemonarch-500m-results/blob/main/runs/bytemonarch-500m/scores.json) |
