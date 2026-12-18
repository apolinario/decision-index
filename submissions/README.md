# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Inference settings | Declared limits |
|---|---|---:|---|---|---|---|---|
| Starlord-4B-v2.6-EVoD-preview ([Starlord-4B-v2.6-EVoD-preview](https://huggingface.co/vincentjinchuan/Starlord-4B-v2.6-EVoD-preview/tree/757b3a068eb5fdd9ad4425e509c6a0ddfe97a143)) | 0.3 | **78.57** | [scores.json](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/resolve/60b9295d6ecb3dcfe176f1f3e22a2d8aeada8daa/runs/starlord-4B-v2.6-EVoD-preview/scores.json) · [complete run](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/tree/60b9295d6ecb3dcfe176f1f3e22a2d8aeada8daa/runs/starlord-4B-v2.6-EVoD-preview) | `di_engine:DecisionIndexEngine`, kit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` | 64 independent NVIDIA L20Z workers | Batch 1, BF16, FP32 softmax, adaptive-depth + selective Dual-LoRA EVoD (`bal`), CUDA Graph | 131,072 tokens and 512 choices |
