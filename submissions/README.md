# Submissions

| Board | Model | Hub repo | Results | Engine and options | Kit commit | Hardware | Resolution | Declared limits |
|---|---|---|---|---|---|---|---|---|
| **vision** | sleabhac | [Model](https://huggingface.co/plantwaterer/sleabhac/tree/16c4ae279e6391d684ef486853f5b1b9e119b634) | [Run](https://huggingface.co/plantwaterer/sleabhac/tree/16c4ae279e6391d684ef486853f5b1b9e119b634/runs/sleabhac-vision-0.3) ([notes](sleabhac/README.md)) | `sleabhac_engine:Engine`; no options | `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` | 1 x NVIDIA RTX PRO 6000 Blackwell 96GB (`--workers 1`, full scored run + latency); BF16 | Native Qwen3.8-27B ViT capped at 1,638,400 pixels per single image + concurrent ONNX-GPU PP-OCRv5 (timed inside every request) | `choice`, `noul`, `score`; 2 to 255 options; single and multi-image; `max_len=65,536`; single forward pass on Vision with no token decoding |
