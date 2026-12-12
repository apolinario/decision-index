# Model submissions

<!-- if-yfxj-27b-58b-40-60 -->
## IF-YFXJ Text submissions

| Model | DI 0.3 Text Public | Raw Index | Scored requests answered | Result artifacts |
| --- | ---: | ---: | ---: | --- |
| [IF-YFXJ-27B-v4](https://huggingface.co/peng12345/IF-YFXJ-27B-v4/tree/b198fc66c61bed69c864f35243352eb4e596d904) | 74.33 | 80.42 | 140,178 / 140,178 | [Scores](https://huggingface.co/datasets/peng12345/IF-YFXJ-27B-v4-decision-index-results/blob/6aac504e5c9bfcb533cb4d9000cd9e603e3408b6/runs/IF-YFXJ-27B-v4/scores.json) · [Run](<https://huggingface.co/datasets/peng12345/IF-YFXJ-27B-v4-decision-index-results/tree/6aac504e5c9bfcb533cb4d9000cd9e603e3408b6/runs/IF-YFXJ-27B-v4>) |
| [IF-YFXJ-58B-v1](https://huggingface.co/peng12345/IF-YFXJ-58B-v1/tree/44b80b295300f288933f21498e1cc0a7f347f014) | 75.88 | 81.49 | 140,167 / 140,178 | [Scores](https://huggingface.co/datasets/peng12345/IF-YFXJ-58B-v1-decision-index-results/blob/9cc522618a5c4d89fc77c54f3199addbae7ca164/runs/IF-YFXJ-58B-v1/scores.json) · [Run](<https://huggingface.co/datasets/peng12345/IF-YFXJ-58B-v1-decision-index-results/tree/9cc522618a5c4d89fc77c54f3199addbae7ca164/runs/IF-YFXJ-58B-v1>) |

SystemOne HTTP engine from the [pinned official 0.3 evaluation kit](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d). Each public run contains 140,620 inputs and scores 140,178 after 442 official exclusions.

- **27B-v4** used the Qwen3.8-27B backbone in BF16, vLLM 0.31.0, PyTorch 2.13.0+cu130 and Transformers 5.17.0 with bidirectional prompt attention and a 255-option decision head. The run retained 2,351 validated responses and used four A800-SXM4-80GB replicas for the remaining requests. Prefix caching, chunked prefill and the optional none-of-the-above check were disabled. It supports a 32,768-token context. A 10% public evaluation subset informed fusion-weight selection.
- **58B-v1** runs the two bundled members concurrently on separate GPUs. It combines 40% of the 27B-v4 probability with 60% of the Gemma 31B probability for each option ID. The Gemma member uses BF16, PyTorch 2.13.0+cu130, Transformers 5.17.0, packed attention and an independent FP32 255-option decision head. Either member can return an explicit capacity rejection. The published service allows 32,768 tokens per member, up to 255 options and a 4 MiB request body. Four pairs of A800-SXM4-80GB GPUs ran the public suite with one serial HTTP stream per pair and a 1,800-second timeout.
