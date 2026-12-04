# Leaderboard submissions

| Model | Model repository | Public 0.3 results | Public DI | Engine and kit commit | Public run hardware and inference settings |
|---|---|---|---:|---|---|
| [Kestrel-27B-v1](Kestrel-27B-v1/README.md) | [Hugging Face model](https://huggingface.co/xiaodu24/Kestrel-27B-v1/tree/ed0f6b74abc2408ac914bc4c3f63b9d45aaff41b) | [scores.json](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/blob/4e271d594677afab18f24a2f9d3e82b075c1da38/runs/kestrel-27b-v1/scores.json) | 72.77 | `decision-bucketed` archive, `kestrel_engine:KestrelEngine` reference, `25c6ec7` | 7× H100, BF16 SDPA, bidirectional full attention, one replay of zero-based layers 24–35 with blend 0.5, 16 questions / 8,192 padded tokens per batch, 65,536 context tokens and 255 options per question |
