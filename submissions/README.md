# Submissions

<!-- if-yfxj-group-submission -->
## IF-YFXJ Text submissions

| Model | Base or members | Text 0.3 Public | Raw Index | Scored requests answered | Scores and artifacts |
| --- | --- | ---: | ---: | ---: | --- |
| [IF-YFXJ-27B-v4](https://huggingface.co/peng12345/IF-YFXJ-27B-v4/tree/b198fc66c61bed69c864f35243352eb4e596d904) | Qwen3.8-27B | 74.33 | 80.42 | 140,178 / 140,178 | [Scores](https://huggingface.co/datasets/peng12345/IF-YFXJ-27B-v4-decision-index-results/blob/6aac504e5c9bfcb533cb4d9000cd9e603e3408b6/runs/IF-YFXJ-27B-v4/scores.json) · [Run artifacts](https://huggingface.co/datasets/peng12345/IF-YFXJ-27B-v4-decision-index-results/tree/6aac504e5c9bfcb533cb4d9000cd9e603e3408b6/runs/IF-YFXJ-27B-v4) |
| [IF-YFXJ-31B-v1](https://huggingface.co/peng12345/IF-YFXJ-31B-v1/tree/d4161dccd6453defdbb23695e7fc06abf6859d32) | Gemma 4 31B IT | 74.68 | 80.63 | 140,167 / 140,178 | [Scores](https://huggingface.co/datasets/peng12345/IF-YFXJ-31B-v1-decision-index-results/blob/d22c57875dc478ea6c6700f0ab6a7e3452953677/runs/IF-YFXJ-31B-v1/scores.json) · [Run artifacts](https://huggingface.co/datasets/peng12345/IF-YFXJ-31B-v1-decision-index-results/tree/d22c57875dc478ea6c6700f0ab6a7e3452953677/runs/IF-YFXJ-31B-v1) |
| [IF-YFXJ-58B-v1](https://huggingface.co/peng12345/IF-YFXJ-58B-v1/tree/12fe7e540c0489c24d5630fe6d0a04d06acf20d0) | 27B-v4 + 31B-v1 | 75.82 | 81.47 | 140,167 / 140,178 | [Scores](https://huggingface.co/datasets/peng12345/IF-YFXJ-58B-v1-decision-index-results/blob/a821321f1de232320f014e0a0fe0a0f05d04f3ea/runs/IF-YFXJ-58B-v1/scores.json) · [Run artifacts](https://huggingface.co/datasets/peng12345/IF-YFXJ-58B-v1-decision-index-results/tree/a821321f1de232320f014e0a0fe0a0f05d04f3ea/runs/IF-YFXJ-58B-v1) |

Official Decision Index 0.3 HTTP runner at `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` via `POST /v1/systemone`.

- **27B-v4** ran in BF16 with vLLM 0.31.0, PyTorch 2.13.0+cu130 and Transformers 5.17.0. It used bidirectional prompt attention, 0.90 GPU memory utilization and four A800-SXM4-80GB replicas for the remaining requests after the initial 2,351 validated responses. Prefix caching, chunked prefill and the optional none-of-the-above check were disabled. The model supports 32,768 tokens and 255 options. A 10% public evaluation subset informed fusion-weight selection.
- **31B-v1** ran on six A800-SXM4-80GB replicas using Gemma 4 in BF16, PyTorch 2.13.0+cu130, Transformers 5.17.0, packed attention and an independent FP32 255-option readout. Inputs beyond 32,768 tokens received an explicit capacity response.
- **58B-v1** used three pairs of A800-SXM4-80GB GPUs. Each request went to both members concurrently, one GPU per member, with the member settings above. The gateway aligned the answer IDs and weighted probabilities by 56% for the 27B and 44% for the 31B. The gateway propagated explicit member capacity responses. We measured end-to-end request time with the two-GPU deployment.
<!-- /if-yfxj-group-submission -->
