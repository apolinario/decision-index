# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Inference settings | Declared limits |
|---|---|---:|---|---|---|---|---|
| Starlord-27B-v2.2-EVoD-preview ([Starlord-27B-v2.2-EVoD-preview](https://huggingface.co/vincentjinchuan/Starlord-27B-v2.2-EVoD-preview/tree/903435b22628e56495216a683d4541d94f6d712d)) | 0.3 | **81.06** | [scores.json](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/resolve/b9bd6565ed610aab0d5e90442d1f0cca80d2795b/runs/starlord-27B-v2.2-EVoD-preview/scores.json) · [complete run](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/tree/b9bd6565ed610aab0d5e90442d1f0cca80d2795b/runs/starlord-27B-v2.2-EVoD-preview) | `di_engine:DecisionIndexEngine`, kit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` | 64 independent NVIDIA L20Z workers | Batch 1, BF16, FP32 softmax, selective Dual-LoRA EVoD (`econ`), CUDA Graph | 131,072 tokens and 512 choices |
