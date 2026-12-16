# SingVL S1 27B · Decision Index 0.3 Text

Please evaluate SingVL S1 27B on the private Text suite with the **65,536-token batched predictor**. The published model revision includes the weights and the native Decision Index adapter.

| Panel | Public index | Successful requests | Official scorer output |
| --- | ---: | ---: | --- |
| [Text](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/3c475d8921998cff92239759ddb66bed7b5aa80f/runs/text) | **75.76** | 140,178 / 140,178 | [scores.json](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/blob/3c475d8921998cff92239759ddb66bed7b5aa80f/runs/text/scores.json) |

- Download [inclusionAI/SingVL_S1_27B at 4e42b47](https://huggingface.co/inclusionAI/SingVL_S1_27B/tree/4e42b47570d43d46cb45b5e1e5f11a3caa2c8920). The native engine [`inference.engine:D3Engine`](https://huggingface.co/inclusionAI/SingVL_S1_27B/blob/4e42b47570d43d46cb45b5e1e5f11a3caa2c8920/inference/engine.py) calls [`SingVLS1.predict`](https://huggingface.co/inclusionAI/SingVL_S1_27B/blob/4e42b47570d43d46cb45b5e1e5f11a3caa2c8920/inference/model.py). It uses BF16, prefix-bidirectional full attention, causal Gated DeltaNet and no KV cache.
- The [public results](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/3c475d8921998cff92239759ddb66bed7b5aa80f/runs/text) contain complete per-request predictions, run settings and scorer outputs for [Decision Index 0.3](https://github.com/apolinario/decision-index/tree/f5a6e4fd85fed05e77878dfc4966d0568bfb45ec).
- The public Text run used Scheme1 v2 on 16 independent PPU-ZW810E workers with PyTorch 2.9.0 and Transformers 5.2.0. It ran one forward pass per question with the original candidate order and temperature 1.
- For multi-question text requests, the native predictor builds a separate prompt for each question, sorts the prompts by length and batches them within the request. Each forward pass uses up to 65,536 padded tokens. Each answer is read from its own last valid input token. Single-question requests use one forward pass.
- Input limits are 65,536 tokens per prompt and 256 candidates per choice question. Oversized inputs raise `Unsupported`.

The public Text run averaged 785.5 ms per request on PPU, with a median of 229.9 ms and P80 of 499.6 ms. Please report the private score and measure latency on a single RTX PRO 6000.

[Reproduction guide](https://huggingface.co/inclusionAI/SingVL_S1_27B/blob/4e42b47570d43d46cb45b5e1e5f11a3caa2c8920/inference/DECISION_INDEX.md)
