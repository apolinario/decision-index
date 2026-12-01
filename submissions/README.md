# Submissions

| Board | Model | Hub repo | Results | Engine and options | Kit commit | Hardware | Resolution | Declared limits |
|---|---|---|---|---|---|---|---|---|
| **vision** | duilesc | [Model](https://huggingface.co/plantwaterer/duilesc/tree/5d01b505c0b6db703c8f005422f33b2ea93d6e19) | [Run](https://huggingface.co/plantwaterer/duilesc/tree/5d01b505c0b6db703c8f005422f33b2ea93d6e19/runs/duilesc-vision-0.3) ([notes](duilesc/README.md)) | `braid_inkling_engine:Engine`; no options | `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` | 1 x NVIDIA RTX PRO 6000 Blackwell 96GB (`--workers 1`, full scored run + latency); BF16 | Native Inkling-2-Mini ViT (`patch_size=20`), up to 1,638,400 pixels (`max_image_tokens=1,462`), zero external OCR | `choice`, `noul`, `score`; up to 255 options; single and multi-question (`Shared-Prefix` branching); `max_len=16,384`; no token decoding |
