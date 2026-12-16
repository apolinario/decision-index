# SingVL S1 27B · Decision Index 0.3 Vision

Please evaluate SingVL S1 27B on the private Vision suite with the **same native predictor and image settings used for the public run below**. The published model revision includes the weights and the native Decision Index adapter.

| Panel | Public index | Successful requests | Official scorer output |
| --- | ---: | ---: | --- |
| [Vision](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/3c475d8921998cff92239759ddb66bed7b5aa80f/runs/vision) | **84.3352** | 12,210 / 12,210 | [vision-scores.json](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/blob/3c475d8921998cff92239759ddb66bed7b5aa80f/runs/vision/vision-scores.json) |

- Download [inclusionAI/SingVL_S1_27B at 4e42b47](https://huggingface.co/inclusionAI/SingVL_S1_27B/tree/4e42b47570d43d46cb45b5e1e5f11a3caa2c8920). The native engine [`inference.engine:D3Engine`](https://huggingface.co/inclusionAI/SingVL_S1_27B/blob/4e42b47570d43d46cb45b5e1e5f11a3caa2c8920/inference/engine.py) calls [`SingVLS1.predict`](https://huggingface.co/inclusionAI/SingVL_S1_27B/blob/4e42b47570d43d46cb45b5e1e5f11a3caa2c8920/inference/model.py). It uses BF16, prefix-bidirectional full attention, causal Gated DeltaNet and no KV cache.
- The [public results](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/3c475d8921998cff92239759ddb66bed7b5aa80f/runs/vision) contain complete per-request predictions, run settings and scorer outputs for [Decision Index 0.3](https://github.com/apolinario/decision-index/tree/f5a6e4fd85fed05e77878dfc4966d0568bfb45ec).
- The public Vision run used the native predictor on eight independent PPU-ZW810E workers with PyTorch 2.10.0, Transformers 5.13.1 and flash-linear-attention 0.5.2. Each worker handled one request at a time. Images use RGB bicubic resizing with aspect ratio preserved and patch-grid alignment, capped at 1,638,400 pixels per image.
- Input limits are 10,000 tokens per prompt with images, four images per request and 256 candidates per choice question. Oversized inputs raise `Unsupported`.

The public Vision run averaged 653.2 ms per request on PPU, with a median of 534.6 ms and P80 of 955.5 ms. Please report the private score and measure latency on a single RTX PRO 6000.

[Reproduction guide](https://huggingface.co/inclusionAI/SingVL_S1_27B/blob/4e42b47570d43d46cb45b5e1e5f11a3caa2c8920/inference/DECISION_INDEX.md)
