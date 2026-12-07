# Submissions

One row per submitted model. Each model has its own folder with the details.

| Model | HF weights / revision | Public results | Inference code / commit | Hardware and settings |
|---|---|---|---|---|
| Nexus-TinyDecision-L-1.7B | [nexus-syntegra/Nexus-TinyDecision-L-1.7B-v2.0-SystemOne-Jev](https://huggingface.co/nexus-syntegra/Nexus-TinyDecision-L-1.7B-v2.0-SystemOne-Jev) @ `4e24212d` (the weight file the run served, first in the repo at `eac0d6f2`), weights pinned by `SHA256SUMS` in the repo; base `LiquidAI/LFM3-1.7B` @ `1da06bec` | [Decision Index 0.3 run @ 6db54e0e](https://huggingface.co/datasets/nexus-syntegra/nexus-tinydecision-l-1.7b-decision-index/tree/6db54e0e9a79bd167fd77b922efb33f822551e9a/runs/nexus-tinydecision-l-1.7b-v2.0) (index 24.89) | Kit `25c6ec7`, `http` engine. The run was served by the training repository's own runtime, which is unpublished. `nexus_tinydecision/` in the model repository is a standalone port; the agreement between the two is measured in the details | 1 x RTX 5090 (32 GB), `transformers` 5.23.0, `--layout read_twice`, one request at a time, no prompt cap in the public run (start the package with `--max-prompt-tokens 32768`; launch command in the details). [Details](Nexus-TinyDecision-L-1.7B/README.md) |
