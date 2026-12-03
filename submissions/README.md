# Leaderboard submissions

| Model | Model repository | Public 0.3 results | Public DI | Engine and kit commit | Public run hardware and inference settings |
|---|---|---|---:|---|---|
| [Kestrel-27B-v1](Kestrel-27B-v1/README.md) | [Hugging Face model](https://huggingface.co/xiaodu24/Kestrel-27B-v1/tree/5937fee717a612fdc2771c1c9c14facb1650a6e5) | [scores.json](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/blob/2899171541c907dd9f261a7dbdf1da879c799473/runs/kestrel-27b-v1/scores.json) | 72.61 | `decision-bucketed` archive, `kestrel_engine:KestrelEngine` reference, `25c6ec7` | 7× H100 80 GB, BF16 SDPA, bidirectional full attention, one replay of zero-based layers 24–35 with blend 0.5, 16 questions / 8,192 padded tokens per batch, 65,536 context tokens and 255 options per question |
