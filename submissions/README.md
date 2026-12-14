# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Inference settings | Declared limits |
|---|---|---:|---|---|---|---|---|
| Starlord-9B-v2.1-EVoD-preview ([Starlord-9B-v2.1-EVoD-preview](https://huggingface.co/vincentjinchuan/Starlord-9B-v2.1-EVoD-preview/tree/d326652bfe696784e0c342e61029863d929bf4d0)) | 0.3 | **80.02** | [scores.json](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/resolve/949956dd683f387d5b6c4101b7b719bd4dbbae6d/runs/starlord-9B-v2.1-EVoD-preview/scores.json) · [complete run](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/tree/949956dd683f387d5b6c4101b7b719bd4dbbae6d/runs/starlord-9B-v2.1-EVoD-preview) | `di_engine:DecisionIndexEngine`, kit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` | 64 independent NVIDIA L20Z workers | Batch 1, BF16, FP32 softmax, selective Dual-LoRA EVoD (`econ`), CUDA Graph | 131,072 tokens and 512 choices |
