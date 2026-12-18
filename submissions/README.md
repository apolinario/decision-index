# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Inference settings | Declared limits |
|---|---|---:|---|---|---|---|---|
| Starlord-27B-v2.6-EVoD-preview ([Starlord-27B-v2.6-EVoD-preview](https://huggingface.co/vincentjinchuan/Starlord-27B-v2.6-EVoD-preview/tree/a0fd7332f4147108c19f9c8ce02dff057d7c9f5f)) | 0.3 | **82.41** | [scores.json](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/resolve/b70730d12dd30685d6fabcb61cec2607af2c9e04/runs/starlord-27B-v2.6-EVoD-preview/scores.json) · [complete run](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/tree/b70730d12dd30685d6fabcb61cec2607af2c9e04/runs/starlord-27B-v2.6-EVoD-preview) | `di_engine:DecisionIndexEngine`, kit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` | 64 independent NVIDIA L20Z workers | Batch 1, BF16, FP32 softmax, adaptive-depth + selective Dual-LoRA EVoD (`bal`), CUDA Graph | 131,072 tokens and 512 choices |
