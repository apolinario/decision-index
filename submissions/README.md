# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Inference settings | Declared limits |
|---|---|---:|---|---|---|---|---|
| Starlord-4B-v2.2-EVoD-preview ([Starlord-4B-v2.2-EVoD-preview](https://huggingface.co/vincentjinchuan/Starlord-4B-v2.2-EVoD-preview/tree/c16a36372857e213a55a5846f03096990f2d57a7)) | 0.3 | **79.57** | [scores.json](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/resolve/22b8c13a756fa605d76bb4c2886060e2286f26a1/runs/starlord-4B-v2.2-EVoD-preview/scores.json) · [complete run](https://huggingface.co/datasets/vincentjinchuan/Starlord-preview-DI-results/tree/22b8c13a756fa605d76bb4c2886060e2286f26a1/runs/starlord-4B-v2.2-EVoD-preview) | `di_engine:DecisionIndexEngine`, kit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` | 64 independent NVIDIA L20Z workers | Batch 1, BF16, FP32 softmax, selective Dual-LoRA EVoD (`econ`), CUDA Graph | 131,072 tokens and 512 choices |
