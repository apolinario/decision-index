# VisionJEV-v0.2-9B

- Panels: Decision Index 0.3 public **Text** and **Vision**.
- [Model and native `d3_server.py` HTTP server](https://huggingface.co/taoszhang/VisionJEV-v0.2-9B/tree/6facb3988b98d2d04ad5d3bf675f57f8c0927933) (BF16, 8.394B total / 7.374B active parameters excluding embeddings; `MODEL_MANIFEST.json` verified).
- [Public Text & Vision 0.3 results dataset](https://huggingface.co/datasets/taoszhang/VisionJEV-v0.2-9B-DI-results/tree/6975c4bd129eaf468bfd5f9ec3b5ab5f251ce0f1) (`runs/text/scores.json`, `runs/text/results.jsonl.gz`, `runs/vision/vision-scores.json`, `runs/vision/results.jsonl.gz`).
- [Decision Index kit](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d).
- Engines & settings: bundled zero-dependency `d3_server.py` (`POST /v1/systemone`, BF16, `temperature=1.0`, up to 255 choice candidates, no truncation, `image_max_pixels=1638400`) driven by the kit's built-in `http` engine for Text (7 independent single-GPU A800-80GB replicas) and `decide` engine (`protocol=decisions`, `path=/v1/systemone`, `max_pixels=1638400`) for Vision (8 independent single-GPU A800-80GB replicas).
- **Public Text 0.3**: **62.30** (`balanced_raw`: 71.76, `breadth_skill`: 60.99; `140,178 / 140,178`, `complete: true`, 0 errors, 0 unsupported).
- **Public Vision 0.3**: **75.66** (`12,210 / 12,210`, `complete: true`, `missing_rows: 0`, observed max 1,638,400 pixels/image).
